module Glam_kcore_all

using Finch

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#1703 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1703, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_6dd0c029c7b848cfbc46ae5b274ec364_scalars(v0,v1)
        v1[] := finch_size(v0,0)
        return v1,v0
    end
end)

function kernel_6dd0c029c7b848cfbc46ae5b274ec364(v0, v1)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_results = kernel_6dd0c029c7b848cfbc46ae5b274ec364_scalars(v0, glam_s_v1)
    glam_scalar_store!(v1, glam_s_v1)
    return map(x -> x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #init_arg#1705 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1705, G, frontier
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_f2796ab0242b4f3aa64b7e2ec548100b_scalars(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

function kernel_f2796ab0242b4f3aa64b7e2ec548100b(v0, v1, v2)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_results = kernel_f2796ab0242b4f3aa64b7e2ec548100b_scalars(v0, v1, glam_s_v2)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1707 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_nnz_count#1724 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#1707, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#1724
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_efe5c389f5584f1c9eb62ffc9fe674a1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v3 .= 0
        for v15 = 1:v9
            for v16 = 1:v10
                v3[v15] += v0[v16,v15]
            end
        end
        v4 .= false
        v8 .= 0
        for v17 = 1:v9
            let v18 = v3[v17]
                v4[v17] <<Finch.initwrite(false)>>= (v18 > 0)
                v8[] += !isequal((v18 > 0),false)
            end
        end
        v5 .= 0
        for v19 = 1:v9
            v5[] += v4[v19]
        end
        v6[] := 0
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v7,v0,v1,v3,v2,v6,v4,v5,v8
    end
end)

function kernel_efe5c389f5584f1c9eb62ffc9fe674a1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_efe5c389f5584f1c9eb62ffc9fe674a1_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 3
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#1707 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1722 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #condition#1707, #init_arg#1722, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_bbd5e578d8a543aea3a6ea25ac501e9b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := finch_size(v0,0)
        return v1,v2,v3,v4,v11,v5,v6,v7,v8,v9,v0,v10
    end
end)

function kernel_bbd5e578d8a543aea3a6ea25ac501e9b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_bbd5e578d8a543aea3a6ea25ac501e9b_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 4
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#1707 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1736 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #condition#1707, #init_arg#1736, #remaining_alt#1721, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_a8dd2cd6321e41de84fe788bf1ba3270_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := finch_size(v0,0)
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_a8dd2cd6321e41de84fe788bf1ba3270(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_a8dd2cd6321e41de84fe788bf1ba3270_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 5
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1708 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #condition#1708, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_97fb3fd917d946918916c3c69452b9be_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v0[] += 1
        v11 .= false
        for v26 = 1:v16
            let v27 = v1[v26]
                if !isequal(isequal(v27,v0[]),false)
                    v11[v26] <<Finch.initwrite(false)>>= isequal(v27,v0[])
                end
            end
        end
        v12 .= 0
        for v28 = 1:v16
            v12[] += v11[v28]
        end
        for v29 = 1:v17
            if v2[v29]
                v3[v29] := v0[]
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        v14[] := true
        v15[] := false
        return v4,v5,v6,v13,v7,v15,v8,v14,v9,v3,v1,v11,v12,v0,v2,v10
    end
end)

function kernel_97fb3fd917d946918916c3c69452b9be(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_97fb3fd917d946918916c3c69452b9be_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#1699 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_884e6622351745e4a953271b47edd581_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_884e6622351745e4a953271b47edd581(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_884e6622351745e4a953271b47edd581_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: #remaining_stored#1726 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#1727 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_11cf591d39164cf2ad35fb3c8caf1d22_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(min(v0[],max(finch_size(v1,0),1)),finch_size(v2,0))
        v15[] := (v14[] > (0.04 * finch_size(v2,0)))
        return v3,v4,v5,v1,v6,v7,v15,v8,v9,v10,v11,v12,v2,v13
    end
end)

function kernel_11cf591d39164cf2ad35fb3c8caf1d22(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_11cf591d39164cf2ad35fb3c8caf1d22_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_count#1724 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_delta#2066 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#1724
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_2744898d7a0345c4b7d92649cede8c61_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v25 = 1:v15
            v14[] += Finch.and(v0[v25],v1[v25])
        end
        v13[] += -(v14[])
        for v26 = 1:v15
            v0[v26] &= !(v1[v26])
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13
    end
end)

function kernel_2744898d7a0345c4b7d92649cede8c61(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_2744898d7a0345c4b7d92649cede8c61_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: #remaining_stored#1728 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#1729 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_to_sparse#1729, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_343f35bc95f9427e9f67112c4788edf8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := (v0[] > (0.04 * finch_size(v1,0)))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v2,v3,v4,v5,v6,v7,v15,v14,v8,v9,v10,v11,v12,v1,v13
    end
end)

function kernel_343f35bc95f9427e9f67112c4788edf8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_343f35bc95f9427e9f67112c4788edf8_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 10
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_9b1c52ca8b5a4c848380ed8fd9fca1ff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v24 = 1:v14
            let v25 = v0[v24]
                if !isequal(v25,false)
                    v13[v24] <<Finch.initwrite(false)>>= v25
                end
            end
        end
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v0,v12
    end
end)

function kernel_9b1c52ca8b5a4c848380ed8fd9fca1ff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_9b1c52ca8b5a4c848380ed8fd9fca1ff_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 11
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_9981bd14dcb24af78d527829e3268bd7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v24 = 1:v14
            let v25 = v1[v24]
                let v26 = v0[v24]
                    if !isequal(Finch.and(v26,!(v25)),false)
                        v13[v24] <<Finch.initwrite(false)>>= Finch.and(v26,!(v25))
                    end
                end
            end
        end
        return v2,v3,v4,v1,v5,v13,v6,v7,v8,v9,v10,v11,v0,v12
    end
end)

function kernel_9981bd14dcb24af78d527829e3268bd7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_9981bd14dcb24af78d527829e3268bd7_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 12
# arguments: ##remaining_alt#1721_stored#1730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#1731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_11cf591d39164cf2ad35fb3c8caf1d22

# block kernel 13
# arguments: #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_nnz_count#1724 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#1724
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_5adabbe5b8b048d8b751f1a554f28f88_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        v13 .= 0
        for v24 = 1:v14
            let v25 = v1[v24]
                let v26 = v0[v24]
                    v12[v24] <<Finch.initwrite(false)>>= Finch.and(v26,!(v25))
                    v13[] += !isequal(Finch.and(v26,!(v25)),false)
                end
            end
        end
        return v2,v3,v4,v1,v5,v0,v6,v7,v8,v9,v10,v12,v11,v13
    end
end)

function kernel_5adabbe5b8b048d8b751f1a554f28f88(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_5adabbe5b8b048d8b751f1a554f28f88_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 14
# arguments: #remaining_stored#1732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#1733 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_to_sparse#1733, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_343f35bc95f9427e9f67112c4788edf8

# block kernel 15
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_9b1c52ca8b5a4c848380ed8fd9fca1ff

# block kernel 16
# arguments: #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_900e3b0de66d442cb0ba1edb79720c4f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v24 = 1:v14
            v0[v24] &= !(v1[v24])
        end
        return v2,v3,v4,v1,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_900e3b0de66d442cb0ba1edb79720c4f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_900e3b0de66d442cb0ba1edb79720c4f_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 17
# arguments: #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_in_dense#1723, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_43cfaaa0e62140f7aff2e22f54d582a5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v14,v0,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_43cfaaa0e62140f7aff2e22f54d582a5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_43cfaaa0e62140f7aff2e22f54d582a5_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 18
# arguments: #remaining_stored#1726 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_stored#1749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#1727 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5e0dcaf09ba54ab88333a89d39ce9668_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(min(v0[],max((finch_size(v1,0) - v2[]),1)),finch_size(v3,0))
        v16[] := (v15[] > (0.04 * finch_size(v3,0)))
        return v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v1,v13,v3,v14
    end
end)

function kernel_5e0dcaf09ba54ab88333a89d39ce9668(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_5e0dcaf09ba54ab88333a89d39ce9668_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 19
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_count#1724 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_delta#2514 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#1724
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_84d971a53b0c45b59ccd7fb7ab59fb7e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v25 = 1:v15
            v14[] += Finch.and(v0[v25],v1[v25])
        end
        v13[] += -(v14[])
        for v26 = 1:v15
            v0[v26] &= !(v1[v26])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v11,v0,v12,v13
    end
end)

function kernel_84d971a53b0c45b59ccd7fb7ab59fb7e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_84d971a53b0c45b59ccd7fb7ab59fb7e_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 20
# arguments: #remaining_stored#1728 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#1729 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_to_sparse#1729, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_343f35bc95f9427e9f67112c4788edf8

# block kernel 21
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_9b1c52ca8b5a4c848380ed8fd9fca1ff

# block kernel 22
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_ccb643d823ad4e2da195569cd63276ec_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v24 = 1:v14
            let v25 = v1[v24]
                let v26 = v0[v24]
                    if !isequal(Finch.and(v26,!(v25)),false)
                        v13[v24] <<Finch.initwrite(false)>>= Finch.and(v26,!(v25))
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v1,v11,v0,v12
    end
end)

function kernel_ccb643d823ad4e2da195569cd63276ec(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_ccb643d823ad4e2da195569cd63276ec_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 23
# arguments: ##remaining_alt#1721_stored#1730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_stored#1749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#1731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_5e0dcaf09ba54ab88333a89d39ce9668

# block kernel 24
# arguments: #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_nnz_count#1724 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#1724
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_56af4f834af54266aa5c2788b2dec401_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        v13 .= 0
        for v24 = 1:v14
            let v25 = v1[v24]
                let v26 = v0[v24]
                    v12[v24] <<Finch.initwrite(false)>>= Finch.and(v26,!(v25))
                    v13[] += !isequal(Finch.and(v26,!(v25)),false)
                end
            end
        end
        return v2,v3,v4,v5,v6,v0,v7,v8,v9,v1,v10,v12,v11,v13
    end
end)

function kernel_56af4f834af54266aa5c2788b2dec401(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_56af4f834af54266aa5c2788b2dec401_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 25
# arguments: #remaining_stored#1732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#1733 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_to_sparse#1733, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_343f35bc95f9427e9f67112c4788edf8

# block kernel 26
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_9b1c52ca8b5a4c848380ed8fd9fca1ff

# block kernel 27
# arguments: #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_b2bbe5d854e141d8ad653e7a1bf5e98a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v24 = 1:v14
            v0[v24] &= !(v1[v24])
        end
        return v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v1,v11,v12,v13
    end
end)

function kernel_b2bbe5d854e141d8ad653e7a1bf5e98a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_b2bbe5d854e141d8ad653e7a1bf5e98a_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 28
# arguments: #remaining_use_dense#1725 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_in_dense#1723, #remaining_use_dense#1725, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_43cfaaa0e62140f7aff2e22f54d582a5

# block kernel 29
# arguments: #frontier_stored#1714 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_stored#1716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#1718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#1719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#1720 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #push_pull_condition#1720, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_28e16ed9f44a4ec0a88a24697b05959e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16[] := (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v17[] := (max(min(finch_size(v4,0),v3[]),1) * max(min(v0[],v5[]),1))
        v18[] := (v16[] <= v17[])
        return v5,v4,v2,v6,v7,v18,v8,v9,v1,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_28e16ed9f44a4ec0a88a24697b05959e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_28e16ed9f44a4ec0a88a24697b05959e_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 30
# arguments: #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_a2034be87fa64b43b98329ec45276fcd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= 0
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        v13[v27] += Finch.and(Finch.and(v26,v1[v27,v25]),v2[v27])
                    end
                end
            end
        end
        return v3,v4,v5,v0,v6,v7,v1,v8,v9,v13,v10,v11,v2,v12
    end
end)

function kernel_a2034be87fa64b43b98329ec45276fcd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_a2034be87fa64b43b98329ec45276fcd_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 31
# arguments: #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_98f4ef4ec15348ebb689620d2b5d7892_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0
        for v25 = 1:v15
            let v26 = v2[v25]
                if !isequal(v26,false)
                    for v27 = 1:v14
                        v13[v25] += Finch.and(Finch.and(v0[v27],v1[v27,v25]),v26)
                    end
                end
            end
        end
        return v3,v1,v4,v0,v5,v6,v7,v8,v9,v13,v10,v11,v2,v12
    end
end)

function kernel_98f4ef4ec15348ebb689620d2b5d7892(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_98f4ef4ec15348ebb689620d2b5d7892_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 32
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_3b8f1be39572405eb980f7bafec49ad0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= 0
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        v13[v27] += Finch.and(Finch.and(v26,v1[v27,v25]),v2[v27])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v9,v10,v13,v0,v11,v2,v12
    end
end)

function kernel_3b8f1be39572405eb980f7bafec49ad0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_3b8f1be39572405eb980f7bafec49ad0_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 33
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_79c94a0cf23c4afb9bc196baf2b6448e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0
        for v25 = 1:v15
            let v26 = v2[v25]
                if !isequal(v26,false)
                    for v27 = 1:v14
                        v13[v25] += Finch.and(Finch.and(v0[Finch.follow(v27)],v1[v27,v25]),v26)
                    end
                end
            end
        end
        return v3,v1,v4,v5,v6,v7,v8,v9,v10,v13,v0,v11,v2,v12
    end
end)

function kernel_79c94a0cf23c4afb9bc196baf2b6448e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_79c94a0cf23c4afb9bc196baf2b6448e_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 34
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#1700 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #semiring_operand#1711 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #remaining_alt#1721, #remaining_in_dense#1723, #semiring_operand#1711, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_a7103d9c6d3f482cad93f6f2d2253574_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= 0
        for v29 = 1:v16
            v14[v29] <<Finch.initwrite(0)>>= ifelse(v0[v29],(v1[v29] - v2[v29]),0)
        end
        for v30 = 1:v16
            v15[v30] := (v14[v30] <= v3[])
        end
        return v4,v5,v6,v7,v8,v9,v15,v10,v11,v14,v12,v3,v0,v13
    end
end)

function kernel_a7103d9c6d3f482cad93f6f2d2253574(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_a7103d9c6d3f482cad93f6f2d2253574_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 35
# arguments: #semiring_operand#1711 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #remaining_stored#1740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_est#1741 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#1739 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_use_dense#1739, #remaining_alt#1721, #remaining_in_dense#1723, #semiring_operand#1711, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a73ca6f17bd144b7925d3dc07f10c6f6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(max(min(finch_size(v0,0),v1[]),1),finch_size(v2,0))
        v16[] := (v15[] > (0.04 * finch_size(v2,0)))
        return v3,v4,v5,v2,v16,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_a73ca6f17bd144b7925d3dc07f10c6f6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_a73ca6f17bd144b7925d3dc07f10c6f6_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 36
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #semiring_operand#1711 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#1735_nnz_count#1738 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, k, remaining, remaining_count, ##frontier_alt#1735_nnz_count#1738
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_12ea614fe32a4678a63b2131915c16e4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        v14 .= 0
        for v26 = 1:v15
            let v27 = v1[v26]
                let v28 = v0[v26]
                    v13[v26] <<Finch.initwrite(false)>>= Finch.and(v28,v27)
                    v14[] += !isequal(Finch.and(v28,v27),false)
                end
            end
        end
        return v2,v3,v4,v13,v5,v6,v7,v8,v9,v10,v11,v0,v12,v14
    end
end)

function kernel_12ea614fe32a4678a63b2131915c16e4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_12ea614fe32a4678a63b2131915c16e4_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 37
# arguments: ##frontier_alt#1735_stored#1742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#1739 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#1743 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_to_sparse#1743, #frontier_use_dense#1739, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_2317780aeb9747f2a9e0d3bed990326e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := (v0[] > (0.04 * finch_size(v1,0)))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v2,v3,v4,v1,v15,v14,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_2317780aeb9747f2a9e0d3bed990326e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_2317780aeb9747f2a9e0d3bed990326e_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 38
# arguments: #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#1739 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_use_dense#1739, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_242bd19594d540de93c2e7db6d66d57d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v24 = 1:v14
            let v25 = v0[v24]
                if !isequal(v25,false)
                    v13[v24] <<Finch.initwrite(false)>>= v25
                end
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v13,v10,v11,v12
    end
end)

function kernel_242bd19594d540de93c2e7db6d66d57d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_242bd19594d540de93c2e7db6d66d57d_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 39
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #semiring_operand#1711 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1739 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_use_dense#1739, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_272df5cb4758429e8ba8e663309cc4be_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            let v27 = v1[v26]
                let v28 = v0[v26]
                    if !isequal(Finch.and(v28,v27),false)
                        v14[v26] <<Finch.initwrite(false)>>= Finch.and(v28,v27)
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v12,v0,v13
    end
end)

function kernel_272df5cb4758429e8ba8e663309cc4be(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_272df5cb4758429e8ba8e663309cc4be_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 40
# arguments: #frontier_use_dense#1739 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a086f610f9264d74b47130151d3c04eb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v14,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_a086f610f9264d74b47130151d3c04eb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_a086f610f9264d74b47130151d3c04eb_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 41
# arguments: #frontier_stored#1714 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_stored#1716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#1718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#1719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#1720 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #push_pull_condition#1720, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_28e16ed9f44a4ec0a88a24697b05959e

# block kernel 42
# arguments: #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_4990afd7186f4aa59c1f2860fa1690be_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= 0
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        v13[v27] += Finch.and(Finch.and(v26,v1[v27,v25]),v2[Finch.follow(v27)])
                    end
                end
            end
        end
        return v3,v4,v5,v0,v2,v6,v1,v7,v8,v13,v9,v10,v11,v12
    end
end)

function kernel_4990afd7186f4aa59c1f2860fa1690be(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_4990afd7186f4aa59c1f2860fa1690be_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 43
# arguments: #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_b4b5fb5e57304e7ebbe45f366e90f040_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0
        for v25 = 1:v15
            let v26 = v2[v25]
                if !isequal(v26,false)
                    for v27 = 1:v14
                        v13[v25] += Finch.and(Finch.and(v0[v27],v1[v27,v25]),v26)
                    end
                end
            end
        end
        return v3,v1,v4,v0,v2,v5,v6,v7,v8,v13,v9,v10,v11,v12
    end
end)

function kernel_b4b5fb5e57304e7ebbe45f366e90f040(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_b4b5fb5e57304e7ebbe45f366e90f040_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 44
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_cda0c190309f48f1bbaeb74c4cb9d5ac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= 0
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        v13[v27] += Finch.and(Finch.and(v26,v1[v27,v25]),v2[Finch.follow(v27)])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v2,v7,v1,v8,v9,v13,v0,v10,v11,v12
    end
end)

function kernel_cda0c190309f48f1bbaeb74c4cb9d5ac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_cda0c190309f48f1bbaeb74c4cb9d5ac_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 45
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_55aff03814c74a2ca21c641ecde95148_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0
        for v25 = 1:v15
            let v26 = v2[v25]
                if !isequal(v26,false)
                    for v27 = 1:v14
                        v13[v25] += Finch.and(Finch.and(v0[Finch.follow(v27)],v1[v27,v25]),v26)
                    end
                end
            end
        end
        return v3,v1,v4,v5,v2,v6,v7,v8,v9,v13,v0,v10,v11,v12
    end
end)

function kernel_55aff03814c74a2ca21c641ecde95148(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_55aff03814c74a2ca21c641ecde95148_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 46
# arguments: #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#1700 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #semiring_operand#1711 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #remaining_alt#1721, #remaining_in_dense#1723, #semiring_operand#1711, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_9458291c97d64d9b95452917ad30da86_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= 0
        for v29 = 1:v16
            v14[v29] <<Finch.initwrite(0)>>= ifelse(v0[v29],(v1[v29] - v2[v29]),0)
        end
        for v30 = 1:v16
            v15[v30] := (v14[v30] <= v3[])
        end
        return v4,v5,v6,v7,v0,v8,v15,v9,v10,v14,v11,v3,v12,v13
    end
end)

function kernel_9458291c97d64d9b95452917ad30da86(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_9458291c97d64d9b95452917ad30da86_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 47
# arguments: #semiring_operand#1711 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##remaining_alt#1721_stored#1745 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_est#1746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#1744 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_use_dense#1744, #remaining_alt#1721, #remaining_in_dense#1723, #semiring_operand#1711, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_a73ca6f17bd144b7925d3dc07f10c6f6

# block kernel 48
# arguments: #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #semiring_operand#1711 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#1735_nnz_count#1738 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, k, remaining, remaining_count, ##frontier_alt#1735_nnz_count#1738
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_5105201f0bb540779f4f81bb73b7b563_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        v14 .= 0
        for v26 = 1:v15
            let v27 = v1[v26]
                let v28 = v0[v26]
                    v13[v26] <<Finch.initwrite(false)>>= Finch.and(v28,v27)
                    v14[] += !isequal(Finch.and(v28,v27),false)
                end
            end
        end
        return v2,v3,v4,v13,v0,v5,v6,v7,v8,v9,v10,v11,v12,v14
    end
end)

function kernel_5105201f0bb540779f4f81bb73b7b563(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_5105201f0bb540779f4f81bb73b7b563_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, glam_s_v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 49
# arguments: ##frontier_alt#1735_stored#1747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#1744 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#1748 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_to_sparse#1748, #frontier_use_dense#1744, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_2317780aeb9747f2a9e0d3bed990326e

# block kernel 50
# arguments: #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#1744 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_use_dense#1744, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_242bd19594d540de93c2e7db6d66d57d

# block kernel 51
# arguments: #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #semiring_operand#1711 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#1744 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_use_dense#1744, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_d9ea9df8d0554c6c97571d018f3cbf73_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            let v27 = v1[v26]
                let v28 = v0[v26]
                    if !isequal(Finch.and(v28,v27),false)
                        v14[v26] <<Finch.initwrite(false)>>= Finch.and(v28,v27)
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v14,v11,v12,v13
    end
end)

function kernel_d9ea9df8d0554c6c97571d018f3cbf73(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_d9ea9df8d0554c6c97571d018f3cbf73_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 52
# arguments: #frontier_use_dense#1744 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_a086f610f9264d74b47130151d3c04eb

# block kernel 53
# arguments: #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_afeb82d385824fec911c69fb42685c41_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v25 = 1:v15
            v14[] += v0[v25]
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v14,v11,v12,v13
    end
end)

function kernel_afeb82d385824fec911c69fb42685c41(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_afeb82d385824fec911c69fb42685c41_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 54
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_3384f429a7d5422b883cd763a58f7dac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v25 = 1:v15
            v14[] += v0[v25]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v14,v11,v12,v13
    end
end)

function kernel_3384f429a7d5422b883cd763a58f7dac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_3384f429a7d5422b883cd763a58f7dac_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 55
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1708 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #condition#1708, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_in_dense#1723, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0950f29292414124b50f2cde3762a1c4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14
    end
end)

function kernel_0950f29292414124b50f2cde3762a1c4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_0950f29292414124b50f2cde3762a1c4_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 56
# arguments: #remaining_in_dense#1723 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#1734 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, #remaining_in_alt#1734, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ec7df5b8bf66426882175270ee5f4bbf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_ec7df5b8bf66426882175270ee5f4bbf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_ec7df5b8bf66426882175270ee5f4bbf_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 57
# arguments: #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#1737 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_nnz_count#1724 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #frontier_alt#1735, #frontier_in_dense#1737, #remaining_alt#1721, G, decomp, degree, k, remaining, remaining_count, #remaining_nnz_count#1724
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
    Finch.@finch_kernel function kernel_4f21c47222454a34a65969398750cae6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        v12 .= 0
        for v22 = 1:v13
            let v23 = v0[v22]
                v11[v22] <<Finch.initwrite(false)>>= v23
                v12[] += !isequal(v23,false)
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v11,v10,v12
    end
end)

function kernel_4f21c47222454a34a65969398750cae6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_4f21c47222454a34a65969398750cae6_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, v13)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 58
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#1713_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#1713 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#1735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#1721 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#1707 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#1713_stored#1717, #G_T#1713, #G_stored#1715, #condition#1707, #frontier_alt#1735, #remaining_alt#1721, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a871208e562a49288c6c4c58edf6ebc2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v11,v4,v5,v6,v7,v8,v9,v10,v0
    end
end)

function kernel_a871208e562a49288c6c4c58edf6ebc2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_a871208e562a49288c6c4c58edf6ebc2_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Vector{Int64}(undef, d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))

function kcore_all(G)
    local _init_arg_1703, frontier, _init_arg_1705, decomp, degree, remaining, remaining_count, k, _condition_1707, _remaining_nnz_count_1724, _G_T_1713, _G_stored_1715, __G_T_1713_stored_1717, _init_arg_1722, _remaining_alt_1721, _init_arg_1736, _frontier_alt_1735, __frontier_alt_1735_nnz_count_1738, frontier_count, _condition_1708, _remaining_in_dense_1723, _frontier_in_dense_1737, _remaining_count_1699, _remaining_stored_1726, _remaining_est_1727, _remaining_use_dense_1725, _remaining_nnz_delta_2066, _remaining_stored_1728, _remaining_to_sparse_1729, __remaining_alt_1721_stored_1730, _remaining_est_1731, _remaining_stored_1732, _remaining_to_sparse_1733, _frontier_stored_1714, _frontier_stored_1749, _remaining_nnz_delta_2514, _remaining_stored_1716, _push_pull_cost_1718, _push_pull_cost_1719, _push_pull_condition_1720, delta, _degree_1700, _semiring_operand_1711, _remaining_stored_1740, _frontier_est_1741, _frontier_use_dense_1739, __frontier_alt_1735_stored_1742, _frontier_to_sparse_1743, __remaining_alt_1721_stored_1745, _frontier_est_1746, _frontier_use_dense_1744, __frontier_alt_1735_stored_1747, _frontier_to_sparse_1748, _remaining_in_alt_1734
    glam_args = (G, )
    _init_arg_1703 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1703, G, ) = kernel_6dd0c029c7b848cfbc46ae5b274ec364(G, _init_arg_1703)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1703[]))), Int(_init_arg_1703[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1703[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1703 = glam_release!(_init_arg_1703, glam_args)
    _init_arg_1705 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1705, G, frontier, ) = kernel_f2796ab0242b4f3aa64b7e2ec548100b(G, frontier, _init_arg_1705)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_1705[]))), Int(_init_arg_1705[])))
    _init_arg_1705 = glam_release!(_init_arg_1705, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_1707 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    _remaining_nnz_count_1724 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_condition_1707, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_1724, ) = kernel_efe5c389f5584f1c9eb62ffc9fe674a1(G, decomp, frontier, degree, remaining, remaining_count, k, _condition_1707, _remaining_nnz_count_1724, finch_size(G, 0), finch_size(G, 1))
    _G_T_1713 = glam_transpose(G, (1, 0,))
    _G_stored_1715 = glam_dimension_size(G, 1)
    __G_T_1713_stored_1717 = glam_dimension_size(_G_T_1713, 1)
    _init_arg_1722 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _condition_1707, _init_arg_1722, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_bbd5e578d8a543aea3a6ea25ac501e9b(remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _condition_1707, G, decomp, degree, frontier, k, remaining_count, _init_arg_1722)
    _remaining_alt_1721 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1722[]))), Int(_init_arg_1722[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1722[])), Finch.PlusOneVector(Int64[])))
    _init_arg_1722 = glam_release!(_init_arg_1722, glam_args)
    _init_arg_1736 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _condition_1707, _init_arg_1736, _remaining_alt_1721, G, decomp, degree, k, remaining, remaining_count, ) = kernel_a8dd2cd6321e41de84fe788bf1ba3270(frontier, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _condition_1707, _remaining_alt_1721, G, decomp, degree, k, remaining, remaining_count, _init_arg_1736)
    frontier = glam_release!(frontier, glam_args)
    _frontier_alt_1735 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_1736[]))), Int(_init_arg_1736[])))
    _init_arg_1736 = glam_release!(_init_arg_1736, glam_args)
    __frontier_alt_1735_nnz_count_1738 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    while _condition_1707[]
        _condition_1707 = glam_release!(_condition_1707, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_1708 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _remaining_in_dense_1723 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _frontier_in_dense_1737 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _condition_1708, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_97fb3fd917d946918916c3c69452b9be(k, degree, remaining, decomp, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, G, remaining_count, frontier, frontier_count, _condition_1708, _remaining_in_dense_1723, _frontier_in_dense_1737, finch_size(degree, 0), finch_size(remaining, 0))
        while _condition_1708[]
            _condition_1708 = glam_release!(_condition_1708, glam_args)
            _remaining_count_1699 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            glam_release!(remaining_count, glam_args)
            (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_884e6622351745e4a953271b47edd581(remaining_count, frontier_count, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, _remaining_count_1699)
            frontier_count = glam_release!(frontier_count, glam_args)
            if _frontier_in_dense_1737[]
                if _remaining_in_dense_1723[]
                    _remaining_in_dense_1723 = glam_release!(_remaining_in_dense_1723, glam_args)
                    _remaining_stored_1726 = glam_nnz(remaining, _remaining_nnz_count_1724, 0)
                    _remaining_est_1727 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_1725 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_11cf591d39164cf2ad35fb3c8caf1d22(_remaining_stored_1726, _frontier_alt_1735, remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, frontier, k, remaining_count, _remaining_est_1727, _remaining_use_dense_1725)
                    _remaining_est_1727 = glam_release!(_remaining_est_1727, glam_args)
                    _remaining_stored_1726 = glam_release!(_remaining_stored_1726, glam_args)
                    if _remaining_use_dense_1725[]
                        _remaining_nnz_delta_2066 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_1724, ) = kernel_2744898d7a0345c4b7d92649cede8c61(remaining, _frontier_alt_1735, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_count_1724, _remaining_nnz_delta_2066, finch_size(remaining, 0))
                        _remaining_nnz_delta_2066 = glam_release!(_remaining_nnz_delta_2066, glam_args)
                        _remaining_use_dense_1725 = glam_release!(_remaining_use_dense_1725, glam_args)
                        _remaining_stored_1728 = glam_nnz(remaining, _remaining_nnz_count_1724, 0)
                        _remaining_use_dense_1725 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_1729 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_to_sparse_1729, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_343f35bc95f9427e9f67112c4788edf8(_remaining_stored_1728, remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_1725, _remaining_to_sparse_1729)
                        _remaining_stored_1728 = glam_release!(_remaining_stored_1728, glam_args)
                        if _remaining_to_sparse_1729[]
                            _remaining_to_sparse_1729 = glam_release!(_remaining_to_sparse_1729, glam_args)
                            _remaining_alt_1721 = glam_release!(_remaining_alt_1721, glam_args)
                            _remaining_alt_1721 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9b1c52ca8b5a4c848380ed8fd9fca1ff(remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_1721, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_1729 = glam_release!(_remaining_to_sparse_1729, glam_args)
                        end
                    else
                        _remaining_alt_1721 = glam_release!(_remaining_alt_1721, glam_args)
                        _remaining_alt_1721 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9981bd14dcb24af78d527829e3268bd7(remaining, _frontier_alt_1735, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_in_dense_1737, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_1721, finch_size(remaining, 0))
                    end
                else
                    _remaining_in_dense_1723 = glam_release!(_remaining_in_dense_1723, glam_args)
                    __remaining_alt_1721_stored_1730 = glam_dimension_size(_remaining_alt_1721, 0)
                    _remaining_est_1731 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_1725 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_11cf591d39164cf2ad35fb3c8caf1d22(__remaining_alt_1721_stored_1730, _frontier_alt_1735, remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, frontier, k, remaining_count, _remaining_est_1731, _remaining_use_dense_1725)
                    __remaining_alt_1721_stored_1730 = glam_release!(__remaining_alt_1721_stored_1730, glam_args)
                    _remaining_est_1731 = glam_release!(_remaining_est_1731, glam_args)
                    if _remaining_use_dense_1725[]
                        _remaining_nnz_count_1724 = glam_release!(_remaining_nnz_count_1724, glam_args)
                        remaining = glam_release!(remaining, glam_args)
                        remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_1721, 0), ))
                        _remaining_nnz_count_1724 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_1724, ) = kernel_5adabbe5b8b048d8b751f1a554f28f88(_remaining_alt_1721, _frontier_alt_1735, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_in_dense_1737, G, decomp, degree, frontier, k, remaining_count, remaining, _remaining_nnz_count_1724, finch_size(_remaining_alt_1721, 0))
                        _remaining_use_dense_1725 = glam_release!(_remaining_use_dense_1725, glam_args)
                        _remaining_stored_1732 = glam_nnz(remaining, _remaining_nnz_count_1724, 0)
                        _remaining_use_dense_1725 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_1733 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_to_sparse_1733, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_343f35bc95f9427e9f67112c4788edf8(_remaining_stored_1732, remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_1725, _remaining_to_sparse_1733)
                        _remaining_stored_1732 = glam_release!(_remaining_stored_1732, glam_args)
                        if _remaining_to_sparse_1733[]
                            _remaining_to_sparse_1733 = glam_release!(_remaining_to_sparse_1733, glam_args)
                            _remaining_alt_1721 = glam_release!(_remaining_alt_1721, glam_args)
                            _remaining_alt_1721 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9b1c52ca8b5a4c848380ed8fd9fca1ff(remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_1721, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_1733 = glam_release!(_remaining_to_sparse_1733, glam_args)
                        end
                    else
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_900e3b0de66d442cb0ba1edb79720c4f(_remaining_alt_1721, _frontier_alt_1735, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_in_dense_1737, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_remaining_alt_1721, 0))
                    end
                end
                _remaining_in_dense_1723 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_43cfaaa0e62140f7aff2e22f54d582a5(_remaining_use_dense_1725, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_1723)
                _frontier_stored_1714 = glam_nnz(_frontier_alt_1735, __frontier_alt_1735_nnz_count_1738, 0)
            else
                _frontier_stored_1749 = glam_dimension_size(frontier, 0)
                if _remaining_in_dense_1723[]
                    _remaining_in_dense_1723 = glam_release!(_remaining_in_dense_1723, glam_args)
                    _remaining_stored_1726 = glam_nnz(remaining, _remaining_nnz_count_1724, 0)
                    _remaining_est_1727 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_1725 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_5e0dcaf09ba54ab88333a89d39ce9668(_remaining_stored_1726, frontier, _frontier_stored_1749, remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, k, remaining_count, _remaining_est_1727, _remaining_use_dense_1725)
                    _frontier_stored_1749 = glam_release!(_frontier_stored_1749, glam_args)
                    _remaining_est_1727 = glam_release!(_remaining_est_1727, glam_args)
                    _remaining_stored_1726 = glam_release!(_remaining_stored_1726, glam_args)
                    if _remaining_use_dense_1725[]
                        _remaining_nnz_delta_2514 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_1724, ) = kernel_84d971a53b0c45b59ccd7fb7ab59fb7e(remaining, frontier, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, k, remaining_count, _remaining_nnz_count_1724, _remaining_nnz_delta_2514, finch_size(remaining, 0))
                        _remaining_nnz_delta_2514 = glam_release!(_remaining_nnz_delta_2514, glam_args)
                        _remaining_use_dense_1725 = glam_release!(_remaining_use_dense_1725, glam_args)
                        _remaining_stored_1728 = glam_nnz(remaining, _remaining_nnz_count_1724, 0)
                        _remaining_use_dense_1725 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_1729 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_to_sparse_1729, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_343f35bc95f9427e9f67112c4788edf8(_remaining_stored_1728, remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_1725, _remaining_to_sparse_1729)
                        _remaining_stored_1728 = glam_release!(_remaining_stored_1728, glam_args)
                        if _remaining_to_sparse_1729[]
                            _remaining_to_sparse_1729 = glam_release!(_remaining_to_sparse_1729, glam_args)
                            _remaining_alt_1721 = glam_release!(_remaining_alt_1721, glam_args)
                            _remaining_alt_1721 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9b1c52ca8b5a4c848380ed8fd9fca1ff(remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_1721, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_1729 = glam_release!(_remaining_to_sparse_1729, glam_args)
                        end
                    else
                        _remaining_alt_1721 = glam_release!(_remaining_alt_1721, glam_args)
                        _remaining_alt_1721 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_ccb643d823ad4e2da195569cd63276ec(remaining, frontier, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_use_dense_1725, G, decomp, degree, k, remaining_count, _remaining_alt_1721, finch_size(remaining, 0))
                    end
                else
                    _remaining_in_dense_1723 = glam_release!(_remaining_in_dense_1723, glam_args)
                    __remaining_alt_1721_stored_1730 = glam_dimension_size(_remaining_alt_1721, 0)
                    _remaining_est_1731 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_1725 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_5e0dcaf09ba54ab88333a89d39ce9668(__remaining_alt_1721_stored_1730, frontier, _frontier_stored_1749, remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, k, remaining_count, _remaining_est_1731, _remaining_use_dense_1725)
                    __remaining_alt_1721_stored_1730 = glam_release!(__remaining_alt_1721_stored_1730, glam_args)
                    _frontier_stored_1749 = glam_release!(_frontier_stored_1749, glam_args)
                    _remaining_est_1731 = glam_release!(_remaining_est_1731, glam_args)
                    if _remaining_use_dense_1725[]
                        _remaining_nnz_count_1724 = glam_release!(_remaining_nnz_count_1724, glam_args)
                        remaining = glam_release!(remaining, glam_args)
                        remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_1721, 0), ))
                        _remaining_nnz_count_1724 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_1724, ) = kernel_56af4f834af54266aa5c2788b2dec401(_remaining_alt_1721, frontier, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, G, decomp, degree, k, remaining_count, remaining, _remaining_nnz_count_1724, finch_size(_remaining_alt_1721, 0))
                        _remaining_use_dense_1725 = glam_release!(_remaining_use_dense_1725, glam_args)
                        _remaining_stored_1732 = glam_nnz(remaining, _remaining_nnz_count_1724, 0)
                        _remaining_use_dense_1725 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_1733 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_to_sparse_1733, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_343f35bc95f9427e9f67112c4788edf8(_remaining_stored_1732, remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_1725, _remaining_to_sparse_1733)
                        _remaining_stored_1732 = glam_release!(_remaining_stored_1732, glam_args)
                        if _remaining_to_sparse_1733[]
                            _remaining_to_sparse_1733 = glam_release!(_remaining_to_sparse_1733, glam_args)
                            _remaining_alt_1721 = glam_release!(_remaining_alt_1721, glam_args)
                            _remaining_alt_1721 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9b1c52ca8b5a4c848380ed8fd9fca1ff(remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_1721, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_1733 = glam_release!(_remaining_to_sparse_1733, glam_args)
                        end
                    else
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_b2bbe5d854e141d8ad653e7a1bf5e98a(_remaining_alt_1721, frontier, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_use_dense_1725, G, decomp, degree, k, remaining, remaining_count, finch_size(_remaining_alt_1721, 0))
                    end
                end
                _remaining_in_dense_1723 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, _remaining_use_dense_1725, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_43cfaaa0e62140f7aff2e22f54d582a5(_remaining_use_dense_1725, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_1723)
                _frontier_stored_1714 = glam_dimension_size(frontier, 0)
            end
            if _remaining_use_dense_1725[]
                _remaining_use_dense_1725 = glam_release!(_remaining_use_dense_1725, glam_args)
                _remaining_stored_1716 = glam_nnz(remaining, _remaining_nnz_count_1724, 0)
                _push_pull_cost_1718 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_cost_1719 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_condition_1720 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _push_pull_condition_1720, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_28e16ed9f44a4ec0a88a24697b05959e(_frontier_stored_1714, G, _G_stored_1715, _remaining_stored_1716, _G_T_1713, __G_T_1713_stored_1717, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_1718, _push_pull_cost_1719, _push_pull_condition_1720)
                _frontier_stored_1714 = glam_release!(_frontier_stored_1714, glam_args)
                _push_pull_cost_1718 = glam_release!(_push_pull_cost_1718, glam_args)
                _push_pull_cost_1719 = glam_release!(_push_pull_cost_1719, glam_args)
                _remaining_stored_1716 = glam_release!(_remaining_stored_1716, glam_args)
                if _frontier_in_dense_1737[]
                    _frontier_in_dense_1737 = glam_release!(_frontier_in_dense_1737, glam_args)
                    if _push_pull_condition_1720[]
                        _push_pull_condition_1720 = glam_release!(_push_pull_condition_1720, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_a2034be87fa64b43b98329ec45276fcd(_frontier_alt_1735, G, remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _remaining_alt_1721, _remaining_in_dense_1723, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_1735, 0), finch_size(G, 1))
                    else
                        _push_pull_condition_1720 = glam_release!(_push_pull_condition_1720, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_1713, 0), ))
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_98f4ef4ec15348ebb689620d2b5d7892(_frontier_alt_1735, _G_T_1713, remaining, __G_T_1713_stored_1717, _G_stored_1715, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_1735, 0), finch_size(_G_T_1713, 0))
                    end
                else
                    _frontier_in_dense_1737 = glam_release!(_frontier_in_dense_1737, glam_args)
                    if _push_pull_condition_1720[]
                        _push_pull_condition_1720 = glam_release!(_push_pull_condition_1720, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_3b8f1be39572405eb980f7bafec49ad0(frontier, G, remaining, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                    else
                        _push_pull_condition_1720 = glam_release!(_push_pull_condition_1720, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_1713, 0), ))
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_79c94a0cf23c4afb9bc196baf2b6448e(frontier, _G_T_1713, remaining, __G_T_1713_stored_1717, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_1713, 0))
                    end
                end
                _degree_1700 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                _semiring_operand_1711 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(remaining, 0), ))
                glam_release!(degree, glam_args)
                (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, _semiring_operand_1711, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a7103d9c6d3f482cad93f6f2d2253574(remaining, degree, delta, k, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, frontier, remaining_count, _degree_1700, _semiring_operand_1711, finch_size(remaining, 0))
                delta = glam_release!(delta, glam_args)
                _remaining_stored_1740 = glam_nnz(remaining, _remaining_nnz_count_1724, 0)
                _frontier_est_1741 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _frontier_use_dense_1739 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_use_dense_1739, _remaining_alt_1721, _remaining_in_dense_1723, _semiring_operand_1711, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a73ca6f17bd144b7925d3dc07f10c6f6(_semiring_operand_1711, _remaining_stored_1740, _frontier_alt_1735, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_est_1741, _frontier_use_dense_1739)
                _frontier_est_1741 = glam_release!(_frontier_est_1741, glam_args)
                _remaining_stored_1740 = glam_release!(_remaining_stored_1740, glam_args)
                if _frontier_use_dense_1739[]
                    __frontier_alt_1735_nnz_count_1738 = glam_release!(__frontier_alt_1735_nnz_count_1738, glam_args)
                    _frontier_alt_1735 = glam_release!(_frontier_alt_1735, glam_args)
                    _frontier_alt_1735 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                    __frontier_alt_1735_nnz_count_1738 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, __frontier_alt_1735_nnz_count_1738, ) = kernel_12ea614fe32a4678a63b2131915c16e4(remaining, _semiring_operand_1711, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining_count, _frontier_alt_1735, __frontier_alt_1735_nnz_count_1738, finch_size(remaining, 0))
                    _frontier_use_dense_1739 = glam_release!(_frontier_use_dense_1739, glam_args)
                    _semiring_operand_1711 = glam_release!(_semiring_operand_1711, glam_args)
                    __frontier_alt_1735_stored_1742 = glam_nnz(_frontier_alt_1735, __frontier_alt_1735_nnz_count_1738, 0)
                    _frontier_use_dense_1739 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _frontier_to_sparse_1743 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_to_sparse_1743, _frontier_use_dense_1739, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_2317780aeb9747f2a9e0d3bed990326e(__frontier_alt_1735_stored_1742, _frontier_alt_1735, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_use_dense_1739, _frontier_to_sparse_1743)
                    __frontier_alt_1735_stored_1742 = glam_release!(__frontier_alt_1735_stored_1742, glam_args)
                    if _frontier_to_sparse_1743[]
                        _frontier_to_sparse_1743 = glam_release!(_frontier_to_sparse_1743, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_1735, 0), ))
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_use_dense_1739, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_242bd19594d540de93c2e7db6d66d57d(_frontier_alt_1735, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_use_dense_1739, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_1735, 0))
                    else
                        _frontier_to_sparse_1743 = glam_release!(_frontier_to_sparse_1743, glam_args)
                    end
                else
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                    (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_use_dense_1739, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_272df5cb4758429e8ba8e663309cc4be(remaining, _semiring_operand_1711, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_use_dense_1739, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, k, remaining_count, frontier, finch_size(remaining, 0))
                    _semiring_operand_1711 = glam_release!(_semiring_operand_1711, glam_args)
                end
                _frontier_in_dense_1737 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a086f610f9264d74b47130151d3c04eb(_frontier_use_dense_1739, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_1737)
                _frontier_use_dense_1739 = glam_release!(_frontier_use_dense_1739, glam_args)
            else
                _remaining_use_dense_1725 = glam_release!(_remaining_use_dense_1725, glam_args)
                _remaining_stored_1716 = glam_dimension_size(_remaining_alt_1721, 0)
                _push_pull_cost_1718 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_cost_1719 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_condition_1720 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _push_pull_condition_1720, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_28e16ed9f44a4ec0a88a24697b05959e(_frontier_stored_1714, G, _G_stored_1715, _remaining_stored_1716, _G_T_1713, __G_T_1713_stored_1717, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_1718, _push_pull_cost_1719, _push_pull_condition_1720)
                _frontier_stored_1714 = glam_release!(_frontier_stored_1714, glam_args)
                _push_pull_cost_1718 = glam_release!(_push_pull_cost_1718, glam_args)
                _push_pull_cost_1719 = glam_release!(_push_pull_cost_1719, glam_args)
                _remaining_stored_1716 = glam_release!(_remaining_stored_1716, glam_args)
                if _frontier_in_dense_1737[]
                    _frontier_in_dense_1737 = glam_release!(_frontier_in_dense_1737, glam_args)
                    if _push_pull_condition_1720[]
                        _push_pull_condition_1720 = glam_release!(_push_pull_condition_1720, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_4990afd7186f4aa59c1f2860fa1690be(_frontier_alt_1735, G, _remaining_alt_1721, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _remaining_in_dense_1723, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_1735, 0), finch_size(G, 1))
                    else
                        _push_pull_condition_1720 = glam_release!(_push_pull_condition_1720, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_1713, 0), ))
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_b4b5fb5e57304e7ebbe45f366e90f040(_frontier_alt_1735, _G_T_1713, _remaining_alt_1721, __G_T_1713_stored_1717, _G_stored_1715, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_1735, 0), finch_size(_G_T_1713, 0))
                    end
                else
                    _frontier_in_dense_1737 = glam_release!(_frontier_in_dense_1737, glam_args)
                    if _push_pull_condition_1720[]
                        _push_pull_condition_1720 = glam_release!(_push_pull_condition_1720, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_cda0c190309f48f1bbaeb74c4cb9d5ac(frontier, G, _remaining_alt_1721, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_in_dense_1723, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                    else
                        _push_pull_condition_1720 = glam_release!(_push_pull_condition_1720, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_1713, 0), ))
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_55aff03814c74a2ca21c641ecde95148(frontier, _G_T_1713, _remaining_alt_1721, __G_T_1713_stored_1717, _G_stored_1715, _frontier_alt_1735, _remaining_in_dense_1723, G, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_1713, 0))
                    end
                end
                _degree_1700 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_1721, 0), ))
                _semiring_operand_1711 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_remaining_alt_1721, 0), ))
                glam_release!(degree, glam_args)
                (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, _semiring_operand_1711, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9458291c97d64d9b95452917ad30da86(_remaining_alt_1721, degree, delta, k, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_in_dense_1723, G, decomp, frontier, remaining, remaining_count, _degree_1700, _semiring_operand_1711, finch_size(_remaining_alt_1721, 0))
                delta = glam_release!(delta, glam_args)
                __remaining_alt_1721_stored_1745 = glam_dimension_size(_remaining_alt_1721, 0)
                _frontier_est_1746 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _frontier_use_dense_1744 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_use_dense_1744, _remaining_alt_1721, _remaining_in_dense_1723, _semiring_operand_1711, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a73ca6f17bd144b7925d3dc07f10c6f6(_semiring_operand_1711, __remaining_alt_1721_stored_1745, _frontier_alt_1735, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_est_1746, _frontier_use_dense_1744)
                __remaining_alt_1721_stored_1745 = glam_release!(__remaining_alt_1721_stored_1745, glam_args)
                _frontier_est_1746 = glam_release!(_frontier_est_1746, glam_args)
                if _frontier_use_dense_1744[]
                    __frontier_alt_1735_nnz_count_1738 = glam_release!(__frontier_alt_1735_nnz_count_1738, glam_args)
                    _frontier_alt_1735 = glam_release!(_frontier_alt_1735, glam_args)
                    _frontier_alt_1735 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_1721, 0), ))
                    __frontier_alt_1735_nnz_count_1738 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, __frontier_alt_1735_nnz_count_1738, ) = kernel_5105201f0bb540779f4f81bb73b7b563(_remaining_alt_1721, _semiring_operand_1711, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_alt_1735, __frontier_alt_1735_nnz_count_1738, finch_size(_remaining_alt_1721, 0))
                    _frontier_use_dense_1744 = glam_release!(_frontier_use_dense_1744, glam_args)
                    _semiring_operand_1711 = glam_release!(_semiring_operand_1711, glam_args)
                    __frontier_alt_1735_stored_1747 = glam_nnz(_frontier_alt_1735, __frontier_alt_1735_nnz_count_1738, 0)
                    _frontier_use_dense_1744 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _frontier_to_sparse_1748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_to_sparse_1748, _frontier_use_dense_1744, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_2317780aeb9747f2a9e0d3bed990326e(__frontier_alt_1735_stored_1747, _frontier_alt_1735, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_use_dense_1744, _frontier_to_sparse_1748)
                    __frontier_alt_1735_stored_1747 = glam_release!(__frontier_alt_1735_stored_1747, glam_args)
                    if _frontier_to_sparse_1748[]
                        _frontier_to_sparse_1748 = glam_release!(_frontier_to_sparse_1748, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_1735, 0), ))
                        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_use_dense_1744, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_242bd19594d540de93c2e7db6d66d57d(_frontier_alt_1735, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_use_dense_1744, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_1735, 0))
                    else
                        _frontier_to_sparse_1748 = glam_release!(_frontier_to_sparse_1748, glam_args)
                    end
                else
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_1721, 0), ))
                    (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_use_dense_1744, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d9ea9df8d0554c6c97571d018f3cbf73(_remaining_alt_1721, _semiring_operand_1711, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_use_dense_1744, _remaining_in_dense_1723, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_remaining_alt_1721, 0))
                    _semiring_operand_1711 = glam_release!(_semiring_operand_1711, glam_args)
                end
                _frontier_in_dense_1737 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a086f610f9264d74b47130151d3c04eb(_frontier_use_dense_1744, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_1737)
                _frontier_use_dense_1744 = glam_release!(_frontier_use_dense_1744, glam_args)
            end
            if _frontier_in_dense_1737[]
                frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_afeb82d385824fec911c69fb42685c41(_frontier_alt_1735, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_1735, 0))
            else
                frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_3384f429a7d5422b883cd763a58f7dac(frontier, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
            end
            _condition_1708 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _condition_1708, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_0950f29292414124b50f2cde3762a1c4(frontier_count, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_dense_1723, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_1708)
        end
        _condition_1708 = glam_release!(_condition_1708, glam_args)
        _remaining_in_alt_1734 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, _remaining_in_alt_1734, G, decomp, degree, k, remaining, remaining_count, ) = kernel_ec7df5b8bf66426882175270ee5f4bbf(_remaining_in_dense_1723, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_1734)
        _remaining_in_dense_1723 = glam_release!(_remaining_in_dense_1723, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_1734[]
            _remaining_in_alt_1734 = glam_release!(_remaining_in_alt_1734, glam_args)
            _remaining_nnz_count_1724 = glam_release!(_remaining_nnz_count_1724, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_1721, 0), ))
            _remaining_nnz_count_1724 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, _remaining_alt_1721, G, decomp, degree, k, remaining, remaining_count, _remaining_nnz_count_1724, ) = kernel_4f21c47222454a34a65969398750cae6(_remaining_alt_1721, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _frontier_in_dense_1737, G, decomp, degree, k, remaining_count, remaining, _remaining_nnz_count_1724, finch_size(_remaining_alt_1721, 0))
        else
            _remaining_in_alt_1734 = glam_release!(_remaining_in_alt_1734, glam_args)
        end
        if _frontier_in_dense_1737[]
            _frontier_in_dense_1737 = glam_release!(_frontier_in_dense_1737, glam_args)
        else
            _frontier_in_dense_1737 = glam_release!(_frontier_in_dense_1737, glam_args)
        end
        _condition_1707 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _condition_1707, _frontier_alt_1735, _remaining_alt_1721, G, decomp, degree, k, remaining, remaining_count, ) = kernel_a871208e562a49288c6c4c58edf6ebc2(remaining_count, __G_T_1713_stored_1717, _G_T_1713, _G_stored_1715, _frontier_alt_1735, _remaining_alt_1721, G, decomp, degree, k, remaining, _condition_1707)
    end
    _condition_1707 = glam_release!(_condition_1707, glam_args)
    return (decomp, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = kcore_all(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
