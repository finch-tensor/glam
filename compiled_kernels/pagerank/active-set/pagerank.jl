module Glam_pagerank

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#95 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#95, G, damping, max_iter, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_2734ddd6f6f745f2ab61044bdc3d7a8e_scalars(v0,v1,v2,v3,v4)
        v4[] := finch_size(v0,0)
        return v4,v0,v1,v2,v3
    end
end)

function kernel_2734ddd6f6f745f2ab61044bdc3d7a8e(v0, v1, v2, v3, v4)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_results = kernel_2734ddd6f6f745f2ab61044bdc3d7a8e_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #degree#92 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#101 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#101, #degree#92, #rank#93, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_be648c07626a4e8784d9e44e7c2859dd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15)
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

function kernel_be648c07626a4e8784d9e44e7c2859dd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_be648c07626a4e8784d9e44e7c2859dd_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v15)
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
# arguments: #rank#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#92 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#110 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#110, #rank#93, #weight_prev#102, G, degree, iter, max_iter, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_8438800bc89945d1834d6c71f69d45c5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_8438800bc89945d1834d6c71f69d45c5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_8438800bc89945d1834d6c71f69d45c5_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#93 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#94 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#101 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#109 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#103, #condition#101, #init_arg#109, #new_rank#94, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_58f5b6292a554a0b95d45323ef68921d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_58f5b6292a554a0b95d45323ef68921d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_58f5b6292a554a0b95d45323ef68921d_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14, glam_s_v15, v16, v17)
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
# arguments: #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#101 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#94 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#112 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#103, #active_result#108, #condition#101, #init_arg#112, #new_rank#94, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_f9d012d78bfc4a35a8d1e6eb6047f3ca_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := finch_size(v0,0)
        return v1,v0,v2,v13,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_f9d012d78bfc4a35a8d1e6eb6047f3ca(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_f9d012d78bfc4a35a8d1e6eb6047f3ca_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 5
# arguments: #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#101 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#94 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#108_in_dense#113 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#123 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active_result#108_alt#111, ##active_result#108_in_dense#113, #active#103, #active_result#108, #condition#101, #init_arg#123, #new_rank#94, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_c1c127f983314ed386e3adcac6a32b87_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := true
        v15[] := finch_size(v0,0)
        return v1,v14,v0,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_c1c127f983314ed386e3adcac6a32b87(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_c1c127f983314ed386e3adcac6a32b87_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15)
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
# arguments: ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#108_in_dense#113 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#101 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#94 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, ##active_result#108_in_dense#113, #active#103, #active_result#108, #condition#101, #new_rank#94, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_7d6446bb023e49e7af42117df9b82f17_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v16,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_7d6446bb023e49e7af42117df9b82f17(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_7d6446bb023e49e7af42117df9b82f17_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, glam_s_v15, glam_s_v16)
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
# arguments: #new_rank#94 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#103_est#127 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#103_use_dense#126 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#103_alt#122, ##active#103_use_dense#126, ##active_result#108_alt#111, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_95a11ec3e94440d79d999e2cf6d923da_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v29 = 1:v17
            v14[v29] := (v0[v29] / v1[v29])
        end
        v15[] := min(finch_size(v2,0),finch_size(v3,0))
        v16[] := (v15[] > (0.04 * finch_size(v3,0)))
        return v2,v16,v4,v3,v5,v6,v7,v8,v1,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_95a11ec3e94440d79d999e2cf6d923da(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_95a11ec3e94440d79d999e2cf6d923da_scalars(v0, v1, v2, v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, v17)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x, glam_results)
end

# block kernel 8
# arguments: #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#103_nnz_count#125 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#103_alt#122, ##active_result#108_alt#111, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ##active#103_nnz_count#125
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
    Finch.@finch_kernel function kernel_6fbd237212b740ffb5d866ccb5575f84_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_6fbd237212b740ffb5d866ccb5575f84(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_6fbd237212b740ffb5d866ccb5575f84_scalars(v0, v1, v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, v15)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x, glam_results)
end

# block kernel 9
# arguments: ##active#103_stored#128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#103_use_dense#126 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#103_to_sparse#129 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#103_alt#122, ##active#103_to_sparse#129, ##active#103_use_dense#126, ##active_result#108_alt#111, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_1204ad43a7574e0aa694eb7eaacc2971_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := (v0[] > (0.04 * finch_size(v1,0)))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v2,v16,v15,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_1204ad43a7574e0aa694eb7eaacc2971(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_1204ad43a7574e0aa694eb7eaacc2971_scalars(glam_s_v0, v1, v2, v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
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
# arguments: #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#103_use_dense#126 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#103_alt#122, ##active#103_use_dense#126, ##active_result#108_alt#111, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_7c45e06e190e4e0584229dd2c9acfc7c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_7c45e06e190e4e0584229dd2c9acfc7c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_results = kernel_7c45e06e190e4e0584229dd2c9acfc7c_scalars(v0, glam_s_v1, v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 11
# arguments: #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#103_use_dense#126 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#103_alt#122, ##active#103_use_dense#126, ##active_result#108_alt#111, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_15e243a245df4675abb9c195014504ab_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_15e243a245df4675abb9c195014504ab(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_results = kernel_15e243a245df4675abb9c195014504ab_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 12
# arguments: ##active#103_use_dense#126 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active#103_use_dense#126, ##active_result#108_alt#111, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_9ad99d6fb5d441ee9077b68ca033e479_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_9ad99d6fb5d441ee9077b68ca033e479(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_9ad99d6fb5d441ee9077b68ca033e479_scalars(glam_s_v0, v1, v2, v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 13
# arguments: #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_c0200a6b09d7489191991645d7974464_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v26 = 1:v15
            if v0[v26]
                v2[v26] := v1[v26]
            end
        end
        return v3,v4,v5,v0,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

function kernel_c0200a6b09d7489191991645d7974464(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_results = kernel_c0200a6b09d7489191991645d7974464_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 14
# arguments: ##active#103_stored#116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#108_est#118 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#108_use_dense#115 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, ##active_result#108_use_dense#115, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_ba3a534511c046c5997242e9ef7574fb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v18[] := (v17[] > (0.04 * finch_size(v3,0)))
        return v4,v5,v6,v18,v7,v3,v8,v9,v1,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_ba3a534511c046c5997242e9ef7574fb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_ba3a534511c046c5997242e9ef7574fb_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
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
# arguments: #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#108_nnz_count#114 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ##active_result#108_nnz_count#114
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
    Finch.@finch_kernel function kernel_5a8157e5a84840c5825a9f66af456333_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_5a8157e5a84840c5825a9f66af456333(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_5a8157e5a84840c5825a9f66af456333_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v18)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 16
# arguments: ##active_result#108_stored#119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#108_use_dense#115 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_to_sparse#120 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, ##active_result#108_to_sparse#120, ##active_result#108_use_dense#115, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_a24fe1fa39c54657b190cd45353f0b57_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * finch_size(v1,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v4,v17,v16,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_a24fe1fa39c54657b190cd45353f0b57(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_a24fe1fa39c54657b190cd45353f0b57_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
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
# arguments: #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_use_dense#115 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, ##active_result#108_use_dense#115, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_904ea4b5b2424c0b883122a353c4ced9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_904ea4b5b2424c0b883122a353c4ced9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_results = kernel_904ea4b5b2424c0b883122a353c4ced9_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 18
# arguments: #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_use_dense#115 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, ##active_result#108_use_dense#115, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_b68686907a784eb8b161614872e68c16_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_b68686907a784eb8b161614872e68c16(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_results = kernel_b68686907a784eb8b161614872e68c16_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, v15, v16, v18)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 19
# arguments: ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_77226338d6f545788eecde0d801f5340_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v26 = 1:v15
            if v0[v26]
                v2[v26] := v1[v26]
            end
        end
        return v0,v3,v4,v5,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

function kernel_77226338d6f545788eecde0d801f5340(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_results = kernel_77226338d6f545788eecde0d801f5340_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 20
# arguments: ##active#103_stored#116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#108_est#118 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#108_use_dense#115 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, ##active_result#108_use_dense#115, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_ba3a534511c046c5997242e9ef7574fb

# block kernel 21
# arguments: ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#108_nnz_count#114 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ##active_result#108_nnz_count#114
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
    Finch.@finch_kernel function kernel_03e964904bf04ae094308a3ad4841054_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_03e964904bf04ae094308a3ad4841054(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_03e964904bf04ae094308a3ad4841054_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 22
# arguments: ##active_result#108_stored#119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#108_use_dense#115 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_to_sparse#120 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, ##active_result#108_to_sparse#120, ##active_result#108_use_dense#115, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_a24fe1fa39c54657b190cd45353f0b57

# block kernel 23
# arguments: #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_use_dense#115 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, ##active_result#108_use_dense#115, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_904ea4b5b2424c0b883122a353c4ced9

# block kernel 24
# arguments: ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_use_dense#115 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, ##active_result#108_use_dense#115, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_d425fa8e39614c0dbb20b1b866b6c13a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_d425fa8e39614c0dbb20b1b866b6c13a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_results = kernel_d425fa8e39614c0dbb20b1b866b6c13a_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, v14, v15, v16, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 25
# arguments: ##active_result#108_use_dense#115 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#108_in_dense#113 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, ##active_result#108_in_dense#113, ##active_result#108_use_dense#115, #active#103, #active_result#108, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_a94da768c81c401aa71181fca2d7ba43_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v16,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_a94da768c81c401aa71181fca2d7ba43(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_a94da768c81c401aa71181fca2d7ba43_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15, glam_s_v16)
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
# arguments: #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#108_in_dense#113 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#105 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, ##active_result#108_in_dense#113, #active#103, #active_result#108, #new_rank_merged#106, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_bd63f5a971c944e7854810c002347d8c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_bd63f5a971c944e7854810c002347d8c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_results = kernel_bd63f5a971c944e7854810c002347d8c_scalars(v0, v1, v2, v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 27
# arguments: ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_in_dense#113 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#105 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, ##active_result#108_in_dense#113, #active#103, #active_result#108, #new_rank_merged#106, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_a0e8e1e7337a426b9a1d4120f285e821_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_a0e8e1e7337a426b9a1d4120f285e821(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_results = kernel_a0e8e1e7337a426b9a1d4120f285e821_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 28
# arguments: #new_rank_merged#106 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#103_alt#122 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#108_alt#111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#108_in_dense#113 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#103 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#108 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#102 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#94 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#101 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#103_alt#122, ##active#103_in_dense#124, ##active_result#108_alt#111, ##active_result#108_in_dense#113, #active#103, #active_result#108, #condition#101, #new_rank#94, #new_rank_last#104, #weight_prev#102, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_933bff0e71ec42698fd82dc5ae0f433e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_933bff0e71ec42698fd82dc5ae0f433e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_933bff0e71ec42698fd82dc5ae0f433e_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, v13, v14, v15, v16, glam_s_v17, glam_s_v18, v19)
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
# arguments: ##active_result#108_in_dense#113 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#108_in_alt#121 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#103_in_dense#124, ##active_result#108_in_alt#121, rank
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0dcee0a389de486eb908a1430e13c481_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_0dcee0a389de486eb908a1430e13c481(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_0dcee0a389de486eb908a1430e13c481_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 30
# arguments: ##active#103_in_dense#124 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#103_in_alt#130 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#103_in_alt#130, rank
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a09271281203479ca93c85f6c3c80733_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_a09271281203479ca93c85f6c3c80733(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_a09271281203479ca93c85f6c3c80733_scalars(glam_s_v0, v1, glam_s_v2)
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
    local _init_arg_95, rank, degree, _degree_92, teleport, _rank_93, rank_diff, iter, _condition_101, weight, _weight_prev_102, _init_arg_110, _active_103, __active_103_nnz_count_125, new_rank, _new_rank_94, _init_arg_109, _new_rank_last_104, _active_result_108, __active_result_108_nnz_count_114, _init_arg_112, __active_result_108_alt_111, __active_result_108_in_dense_113, _init_arg_123, __active_103_alt_122, __active_103_in_dense_124, __active_103_est_127, __active_103_use_dense_126, __active_103_stored_128, __active_103_to_sparse_129, __active_103_stored_116, _G_stored_117, __active_result_108_est_118, __active_result_108_use_dense_115, __active_result_108_stored_119, __active_result_108_to_sparse_120, _new_rank_new_105, _new_rank_merged_106, __active_result_108_in_alt_121, __active_103_in_alt_130
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_95 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_95, G, damping, max_iter, tolerance, ) = kernel_2734ddd6f6f745f2ab61044bdc3d7a8e(G, damping, max_iter, tolerance, _init_arg_95)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_95[]))), Int(_init_arg_95[])))
    _init_arg_95 = glam_release!(_init_arg_95, glam_args)
    degree = glam_outdegree(G)
    _degree_92 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(degree, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_93 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_101 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_101, _degree_92, _rank_93, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_be648c07626a4e8784d9e44e7c2859dd(degree, damping, G, rank, max_iter, tolerance, _degree_92, teleport, _rank_93, rank_diff, iter, _condition_101, finch_size(degree, 0), finch_size(rank, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_101[]
        _condition_101 = glam_release!(_condition_101, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_93, 0), ))
        _weight_prev_102 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_93, 0), ))
        _init_arg_110 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_110, _rank_93, _weight_prev_102, G, degree, iter, max_iter, teleport, tolerance, weight, ) = kernel_8438800bc89945d1834d6c71f69d45c5(_rank_93, _degree_92, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_102, _init_arg_110, finch_size(_rank_93, 0))
        _degree_92 = glam_release!(_degree_92, glam_args)
        rank = glam_release!(rank, glam_args)
        _active_103 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_110[]))), Int(_init_arg_110[])))
        _init_arg_110 = glam_release!(_init_arg_110, glam_args)
        __active_103_nnz_count_125 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_94 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_101 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_109 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_103, _condition_101, _init_arg_109, _new_rank_94, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_58f5b6292a554a0b95d45323ef68921d(G, weight, teleport, _rank_93, iter, max_iter, tolerance, _active_103, _weight_prev_102, degree, new_rank, _new_rank_94, rank_diff, rank, _condition_101, _init_arg_109, finch_size(G, 0), finch_size(G, 1))
        _rank_93 = glam_release!(_rank_93, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_108 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_109[]))), Int(_init_arg_109[])))
        _init_arg_109 = glam_release!(_init_arg_109, glam_args)
        __active_result_108_nnz_count_114 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        __active_result_108_nnz_count_114 = glam_release!(__active_result_108_nnz_count_114, glam_args)
        _init_arg_112 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_103, _active_result_108, _condition_101, _init_arg_112, _new_rank_94, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_f9d012d78bfc4a35a8d1e6eb6047f3ca(_active_result_108, _active_103, _condition_101, _new_rank_94, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, _init_arg_112)
        __active_result_108_alt_111 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_112[]))), Int(_init_arg_112[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_112[])), Finch.PlusOneVector(Int64[])))
        _init_arg_112 = glam_release!(_init_arg_112, glam_args)
        __active_result_108_in_dense_113 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_123 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_result_108_alt_111, __active_result_108_in_dense_113, _active_103, _active_result_108, _condition_101, _init_arg_123, _new_rank_94, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_c1c127f983314ed386e3adcac6a32b87(_active_103, __active_result_108_alt_111, _active_result_108, _condition_101, _new_rank_94, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_108_in_dense_113, _init_arg_123)
        __active_103_alt_122 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_123[]))), Int(_init_arg_123[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_123[])), Finch.PlusOneVector(Int64[])))
        _init_arg_123 = glam_release!(_init_arg_123, glam_args)
        __active_103_in_dense_124 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_in_dense_113, _active_103, _active_result_108, _condition_101, _new_rank_94, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_7d6446bb023e49e7af42117df9b82f17(__active_103_alt_122, __active_result_108_alt_111, __active_result_108_in_dense_113, _active_103, _active_result_108, _condition_101, _new_rank_94, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, __active_103_in_dense_124)
        while _condition_101[]
            _condition_101 = glam_release!(_condition_101, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_94, 0), ))
            __active_103_est_127 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            __active_103_use_dense_126 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__active_103_alt_122, __active_103_use_dense_126, __active_result_108_alt_111, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_95a11ec3e94440d79d999e2cf6d923da(_new_rank_94, degree, __active_103_alt_122, _active_103, __active_result_108_alt_111, _active_result_108, _new_rank_last_104, _weight_prev_102, G, iter, max_iter, rank, teleport, tolerance, weight, __active_103_est_127, __active_103_use_dense_126, finch_size(_new_rank_94, 0))
            __active_103_est_127 = glam_release!(__active_103_est_127, glam_args)
            __active_103_in_dense_124 = glam_release!(__active_103_in_dense_124, glam_args)
            __active_result_108_in_dense_113 = glam_release!(__active_result_108_in_dense_113, glam_args)
            _new_rank_94 = glam_release!(_new_rank_94, glam_args)
            if __active_103_use_dense_126[]
                __active_103_nnz_count_125 = glam_release!(__active_103_nnz_count_125, glam_args)
                _active_103 = glam_release!(_active_103, glam_args)
                _active_103 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_weight_prev_102, 0), ))
                __active_103_nnz_count_125 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__active_103_alt_122, __active_result_108_alt_111, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_103_nnz_count_125, ) = kernel_6fbd237212b740ffb5d866ccb5575f84(_weight_prev_102, weight, __active_103_alt_122, __active_result_108_alt_111, _active_result_108, _new_rank_last_104, G, degree, iter, max_iter, rank, teleport, tolerance, _active_103, __active_103_nnz_count_125, finch_size(_weight_prev_102, 0))
                __active_103_use_dense_126 = glam_release!(__active_103_use_dense_126, glam_args)
                __active_103_stored_128 = glam_nnz(_active_103, __active_103_nnz_count_125, 0)
                __active_103_use_dense_126 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_103_to_sparse_129 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_103_alt_122, __active_103_to_sparse_129, __active_103_use_dense_126, __active_result_108_alt_111, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_1204ad43a7574e0aa694eb7eaacc2971(__active_103_stored_128, _active_103, __active_103_alt_122, __active_result_108_alt_111, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_103_use_dense_126, __active_103_to_sparse_129)
                __active_103_stored_128 = glam_release!(__active_103_stored_128, glam_args)
                if __active_103_to_sparse_129[]
                    __active_103_to_sparse_129 = glam_release!(__active_103_to_sparse_129, glam_args)
                    __active_103_alt_122 = glam_release!(__active_103_alt_122, glam_args)
                    __active_103_alt_122 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_103, 0), ))
                    (__active_103_alt_122, __active_103_use_dense_126, __active_result_108_alt_111, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_7c45e06e190e4e0584229dd2c9acfc7c(_active_103, __active_103_use_dense_126, __active_result_108_alt_111, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_103_alt_122, finch_size(_active_103, 0))
                else
                    __active_103_to_sparse_129 = glam_release!(__active_103_to_sparse_129, glam_args)
                end
            else
                __active_103_alt_122 = glam_release!(__active_103_alt_122, glam_args)
                __active_103_alt_122 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_102, 0), ))
                (__active_103_alt_122, __active_103_use_dense_126, __active_result_108_alt_111, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_15e243a245df4675abb9c195014504ab(_weight_prev_102, weight, __active_103_use_dense_126, __active_result_108_alt_111, _active_103, _active_result_108, _new_rank_last_104, G, degree, iter, max_iter, rank, teleport, tolerance, __active_103_alt_122, finch_size(_weight_prev_102, 0))
            end
            __active_103_in_dense_124 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__active_103_alt_122, __active_103_in_dense_124, __active_103_use_dense_126, __active_result_108_alt_111, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_9ad99d6fb5d441ee9077b68ca033e479(__active_103_use_dense_126, __active_103_alt_122, __active_result_108_alt_111, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_103_in_dense_124)
            if __active_103_use_dense_126[]
                __active_103_use_dense_126 = glam_release!(__active_103_use_dense_126, glam_args)
                (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_c0200a6b09d7489191991645d7974464(_active_103, weight, _weight_prev_102, __active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, _active_result_108, _new_rank_last_104, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_103, 0))
                __active_103_stored_116 = glam_nnz(_active_103, __active_103_nnz_count_125, 0)
                _G_stored_117 = glam_dimension_size(G, 1)
                __active_result_108_est_118 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_result_108_use_dense_115 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_use_dense_115, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ba3a534511c046c5997242e9ef7574fb(__active_103_stored_116, G, _G_stored_117, _active_result_108, __active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, _active_103, _new_rank_last_104, _weight_prev_102, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_108_est_118, __active_result_108_use_dense_115)
                __active_103_stored_116 = glam_release!(__active_103_stored_116, glam_args)
                __active_result_108_est_118 = glam_release!(__active_result_108_est_118, glam_args)
                _G_stored_117 = glam_release!(_G_stored_117, glam_args)
                if __active_result_108_use_dense_115[]
                    _active_result_108 = glam_release!(_active_result_108, glam_args)
                    _active_result_108 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    __active_result_108_nnz_count_114 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_108_nnz_count_114, ) = kernel_5a8157e5a84840c5825a9f66af456333(_active_103, G, __active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, _new_rank_last_104, _weight_prev_102, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_108, __active_result_108_nnz_count_114, finch_size(_active_103, 0), finch_size(G, 1))
                    __active_result_108_use_dense_115 = glam_release!(__active_result_108_use_dense_115, glam_args)
                    __active_result_108_stored_119 = glam_nnz(_active_result_108, __active_result_108_nnz_count_114, 0)
                    __active_result_108_nnz_count_114 = glam_release!(__active_result_108_nnz_count_114, glam_args)
                    __active_result_108_use_dense_115 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_result_108_to_sparse_120 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_to_sparse_120, __active_result_108_use_dense_115, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_a24fe1fa39c54657b190cd45353f0b57(__active_result_108_stored_119, _active_result_108, __active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, _active_103, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_108_use_dense_115, __active_result_108_to_sparse_120)
                    __active_result_108_stored_119 = glam_release!(__active_result_108_stored_119, glam_args)
                    if __active_result_108_to_sparse_120[]
                        __active_result_108_to_sparse_120 = glam_release!(__active_result_108_to_sparse_120, glam_args)
                        __active_result_108_alt_111 = glam_release!(__active_result_108_alt_111, glam_args)
                        __active_result_108_alt_111 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_108, 0), ))
                        (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_use_dense_115, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_904ea4b5b2424c0b883122a353c4ced9(_active_result_108, __active_103_alt_122, __active_103_in_dense_124, __active_result_108_use_dense_115, _active_103, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_108_alt_111, finch_size(_active_result_108, 0))
                    else
                        __active_result_108_to_sparse_120 = glam_release!(__active_result_108_to_sparse_120, glam_args)
                    end
                else
                    __active_result_108_alt_111 = glam_release!(__active_result_108_alt_111, glam_args)
                    __active_result_108_alt_111 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_use_dense_115, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_b68686907a784eb8b161614872e68c16(_active_103, G, __active_103_alt_122, __active_103_in_dense_124, __active_result_108_use_dense_115, _active_result_108, _new_rank_last_104, _weight_prev_102, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_108_alt_111, finch_size(_active_103, 0), finch_size(G, 1))
                end
            else
                __active_103_use_dense_126 = glam_release!(__active_103_use_dense_126, glam_args)
                (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_77226338d6f545788eecde0d801f5340(__active_103_alt_122, weight, _weight_prev_102, __active_103_in_dense_124, __active_result_108_alt_111, _active_103, _active_result_108, _new_rank_last_104, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_103_alt_122, 0))
                __active_103_stored_116 = glam_dimension_size(__active_103_alt_122, 0)
                _G_stored_117 = glam_dimension_size(G, 1)
                __active_result_108_est_118 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_result_108_use_dense_115 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_use_dense_115, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ba3a534511c046c5997242e9ef7574fb(__active_103_stored_116, G, _G_stored_117, _active_result_108, __active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, _active_103, _new_rank_last_104, _weight_prev_102, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_108_est_118, __active_result_108_use_dense_115)
                __active_103_stored_116 = glam_release!(__active_103_stored_116, glam_args)
                __active_result_108_est_118 = glam_release!(__active_result_108_est_118, glam_args)
                _G_stored_117 = glam_release!(_G_stored_117, glam_args)
                if __active_result_108_use_dense_115[]
                    _active_result_108 = glam_release!(_active_result_108, glam_args)
                    _active_result_108 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                    __active_result_108_nnz_count_114 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_108_nnz_count_114, ) = kernel_03e964904bf04ae094308a3ad4841054(__active_103_alt_122, G, __active_103_in_dense_124, __active_result_108_alt_111, _active_103, _new_rank_last_104, _weight_prev_102, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_108, __active_result_108_nnz_count_114, finch_size(__active_103_alt_122, 0), finch_size(G, 1))
                    __active_result_108_use_dense_115 = glam_release!(__active_result_108_use_dense_115, glam_args)
                    __active_result_108_stored_119 = glam_nnz(_active_result_108, __active_result_108_nnz_count_114, 0)
                    __active_result_108_nnz_count_114 = glam_release!(__active_result_108_nnz_count_114, glam_args)
                    __active_result_108_use_dense_115 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_result_108_to_sparse_120 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_to_sparse_120, __active_result_108_use_dense_115, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_a24fe1fa39c54657b190cd45353f0b57(__active_result_108_stored_119, _active_result_108, __active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, _active_103, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_108_use_dense_115, __active_result_108_to_sparse_120)
                    __active_result_108_stored_119 = glam_release!(__active_result_108_stored_119, glam_args)
                    if __active_result_108_to_sparse_120[]
                        __active_result_108_to_sparse_120 = glam_release!(__active_result_108_to_sparse_120, glam_args)
                        __active_result_108_alt_111 = glam_release!(__active_result_108_alt_111, glam_args)
                        __active_result_108_alt_111 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_result_108, 0), ))
                        (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_use_dense_115, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_904ea4b5b2424c0b883122a353c4ced9(_active_result_108, __active_103_alt_122, __active_103_in_dense_124, __active_result_108_use_dense_115, _active_103, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_108_alt_111, finch_size(_active_result_108, 0))
                    else
                        __active_result_108_to_sparse_120 = glam_release!(__active_result_108_to_sparse_120, glam_args)
                    end
                else
                    __active_result_108_alt_111 = glam_release!(__active_result_108_alt_111, glam_args)
                    __active_result_108_alt_111 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_use_dense_115, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d425fa8e39614c0dbb20b1b866b6c13a(__active_103_alt_122, G, __active_103_in_dense_124, __active_result_108_use_dense_115, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_108_alt_111, finch_size(__active_103_alt_122, 0), finch_size(G, 1))
                end
            end
            __active_result_108_in_dense_113 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_in_dense_113, __active_result_108_use_dense_115, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_a94da768c81c401aa71181fca2d7ba43(__active_result_108_use_dense_115, __active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, _active_103, _active_result_108, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_108_in_dense_113)
            if __active_result_108_use_dense_115[]
                __active_result_108_use_dense_115 = glam_release!(__active_result_108_use_dense_115, glam_args)
                _new_rank_new_105 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_108, 0), ))
                _new_rank_merged_106 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_108, 0), ))
                (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_in_dense_113, _active_103, _active_result_108, _new_rank_merged_106, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_bd63f5a971c944e7854810c002347d8c(_active_result_108, G, weight, _new_rank_last_104, __active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_in_dense_113, _active_103, _weight_prev_102, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_105, _new_rank_merged_106, finch_size(_active_result_108, 0), finch_size(G, 0))
                _new_rank_last_104 = glam_release!(_new_rank_last_104, glam_args)
                _new_rank_new_105 = glam_release!(_new_rank_new_105, glam_args)
                weight = glam_release!(weight, glam_args)
            else
                __active_result_108_use_dense_115 = glam_release!(__active_result_108_use_dense_115, glam_args)
                _new_rank_new_105 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_108_alt_111, 0), ))
                _new_rank_merged_106 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_108_alt_111, 0), ))
                (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_in_dense_113, _active_103, _active_result_108, _new_rank_merged_106, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_a0e8e1e7337a426b9a1d4120f285e821(__active_result_108_alt_111, G, weight, _new_rank_last_104, __active_103_alt_122, __active_103_in_dense_124, __active_result_108_in_dense_113, _active_103, _active_result_108, _weight_prev_102, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_105, _new_rank_merged_106, finch_size(__active_result_108_alt_111, 0), finch_size(G, 0))
                _new_rank_last_104 = glam_release!(_new_rank_last_104, glam_args)
                _new_rank_new_105 = glam_release!(_new_rank_new_105, glam_args)
                weight = glam_release!(weight, glam_args)
            end
            _new_rank_last_104 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_106, 0), ))
            _new_rank_94 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_106, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_101 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_in_dense_113, _active_103, _active_result_108, _condition_101, _new_rank_94, _new_rank_last_104, _weight_prev_102, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_933bff0e71ec42698fd82dc5ae0f433e(_new_rank_merged_106, teleport, rank, iter, max_iter, tolerance, __active_103_alt_122, __active_103_in_dense_124, __active_result_108_alt_111, __active_result_108_in_dense_113, _active_103, _active_result_108, _weight_prev_102, G, degree, _new_rank_last_104, _new_rank_94, rank_diff, _condition_101, finch_size(_new_rank_merged_106, 0))
            _new_rank_merged_106 = glam_release!(_new_rank_merged_106, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
        end
        _condition_101 = glam_release!(_condition_101, glam_args)
        __active_result_108_in_alt_121 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_103_in_dense_124, __active_result_108_in_alt_121, rank, ) = kernel_0dcee0a389de486eb908a1430e13c481(__active_result_108_in_dense_113, __active_103_in_dense_124, rank, __active_result_108_in_alt_121)
        __active_103_alt_122 = glam_release!(__active_103_alt_122, glam_args)
        __active_103_nnz_count_125 = glam_release!(__active_103_nnz_count_125, glam_args)
        __active_result_108_alt_111 = glam_release!(__active_result_108_alt_111, glam_args)
        __active_result_108_in_dense_113 = glam_release!(__active_result_108_in_dense_113, glam_args)
        _active_103 = glam_release!(_active_103, glam_args)
        _active_result_108 = glam_release!(_active_result_108, glam_args)
        _new_rank_94 = glam_release!(_new_rank_94, glam_args)
        _new_rank_last_104 = glam_release!(_new_rank_last_104, glam_args)
        _weight_prev_102 = glam_release!(_weight_prev_102, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_108_in_alt_121[]
            __active_result_108_in_alt_121 = glam_release!(__active_result_108_in_alt_121, glam_args)
        else
            __active_result_108_in_alt_121 = glam_release!(__active_result_108_in_alt_121, glam_args)
        end
        __active_103_in_alt_130 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_103_in_alt_130, rank, ) = kernel_a09271281203479ca93c85f6c3c80733(__active_103_in_dense_124, rank, __active_103_in_alt_130)
        __active_103_in_dense_124 = glam_release!(__active_103_in_dense_124, glam_args)
        if __active_103_in_alt_130[]
            __active_103_in_alt_130 = glam_release!(__active_103_in_alt_130, glam_args)
        else
            __active_103_in_alt_130 = glam_release!(__active_103_in_alt_130, glam_args)
        end
        break
    end
    _condition_101 = glam_release!(_condition_101, glam_args)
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
