module Glam_multi_source_sssp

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#54 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#55 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#54, #init_arg#55, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_b734cb21634d443498f7304503808e98_scalars(v0,v1,v2,v3)
        v2[] := finch_size(v0,0)
        v3[] := finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

function kernel_b734cb21634d443498f7304503808e98(v0, v1, v2, v3)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_b734cb21634d443498f7304503808e98_scalars(v0, v1, glam_s_v2, glam_s_v3)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#62 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#63 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#57_nnz_count#68 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#56, #active#57, #init_arg#62, #init_arg#63, D, G, ##active#57_nnz_count#68
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_b07a6c00d11f4e9ab31f2cd918e52f56_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v3 .= Inf
        for v21 = 1:v9
            for v22 = 1:v10
                v3[v22,v21] <<Finch.initwrite(Inf)>>= ifelse(v0[v22,v21],0.0,Inf)
            end
        end
        v4 .= Inf
        v8 .= 0
        v5 .= Inf
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v3[v24,v23]
                    v4[v24,v23] <<Finch.initwrite(Inf)>>= v25
                    v8[] += !isequal(v25,Inf)
                    v5[v24,v23] <<Finch.initwrite(Inf)>>= v25
                end
            end
        end
        v6[] := finch_size(v1,0)
        v7[] := finch_size(v1,1)
        return v5,v4,v6,v7,v3,v2,v8
    end
end)

function kernel_b07a6c00d11f4e9ab31f2cd918e52f56(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_b07a6c00d11f4e9ab31f2cd918e52f56_scalars(v0, v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x, glam_results)
end

# block kernel 2
# arguments: #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#59 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#65 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#66 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_new_new#58, #D_prev#56, #active#57, #changed#59, #init_arg#65, #init_arg#66, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_10da020780bf483aa713d1315dd13750_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := true
        v6[] := finch_size(v0,0)
        v7[] := finch_size(v0,1)
        return v1,v2,v0,v5,v6,v7,v3,v4
    end
end)

function kernel_10da020780bf483aa713d1315dd13750(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_10da020780bf483aa713d1315dd13750_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 3
# arguments: #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#59 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#57_in_dense#67 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#80 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#81 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#57_alt#64, ##active#57_in_dense#67, #D_new_new#58, #D_prev#56, #active#57, #changed#59, #init_arg#80, #init_arg#81, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_d9333655b9fc4ba6aef838f70805c4dc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := true
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v1,v7,v0,v2,v3,v4,v8,v9,v5,v6
    end
end)

function kernel_d9333655b9fc4ba6aef838f70805c4dc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_d9333655b9fc4ba6aef838f70805c4dc_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 4
# arguments: ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#57_in_dense#67 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#59 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, ##active#57_in_dense#67, #D_new_new#58, #D_prev#56, #active#57, #changed#59, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_869f410dfb3f4490bb6c6d18dce78ec3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_869f410dfb3f4490bb6c6d18dce78ec3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_869f410dfb3f4490bb6c6d18dce78ec3_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 5
# arguments: ##active#57_stored#85 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#57_stored#86 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_est#88 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#58_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_use_dense#84, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_08f69842da5d4bfbbceb07bf6d53127d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min(((max(v0[],1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v12[] := (v11[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v12,v6,v4,v7,v3,v8,v9,v10,v2
    end
end)

function kernel_08f69842da5d4bfbbceb07bf6d53127d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_08f69842da5d4bfbbceb07bf6d53127d_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_nnz_count#83 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#58_alt#79, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G, ##D_new_new#58_nnz_count#83
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_4451c230eb87499a8a4135e125ad602c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v8 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            v8[v27,v24] <<min>>= (v26 + v1[v27,v25])
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v28 = 1:v10
            for v29 = 1:v13
                v9[] += !isequal(v8[v29,v28],Inf)
            end
        end
        return v2,v3,v8,v4,v5,v6,v0,v7,v1,v9
    end
end)

function kernel_4451c230eb87499a8a4135e125ad602c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_4451c230eb87499a8a4135e125ad602c_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 7
# arguments: ##D_new_new#58_stored#89 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#58_stored#90 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#58_to_sparse#91 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_to_sparse#91, ##D_new_new#58_use_dense#84, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_57bd966473a94491a0d1547a6cf1d939_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v3,v12,v11,v4,v2,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_57bd966473a94491a0d1547a6cf1d939(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_57bd966473a94491a0d1547a6cf1d939_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_use_dense#84, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_d92556adf59a46bfbb6e109a848bdc09_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        v9[v25,v24] <<Finch.initwrite(Inf)>>= v26
                    end
                end
            end
        end
        return v9,v1,v2,v0,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_d92556adf59a46bfbb6e109a848bdc09(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_d92556adf59a46bfbb6e109a848bdc09_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 9
# arguments: #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_use_dense#84, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_49957f599f964884b3b8689ac437eaa4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            let v28 = v1[v27,v25]
                                if !isequal((v26 + v28),Inf)
                                    v9[v27,v24] <<min>>= (v26 + v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v9,v2,v3,v4,v5,v6,v7,v0,v8,v1
    end
end)

function kernel_49957f599f964884b3b8689ac437eaa4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_49957f599f964884b3b8689ac437eaa4_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 10
# arguments: ##D_new_new#58_use_dense#84 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_14e195f8956b4b8a84dfe9f21218562a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_14e195f8956b4b8a84dfe9f21218562a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_14e195f8956b4b8a84dfe9f21218562a_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#57_alt#64_stored#93 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_est#95 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#58_use_dense#92 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_use_dense#92, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3558dfaaebed47c69fbd4de2da699f7e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min(((max(finch_size(v0,0),1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v11[] := (v10[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v11,v0,v4,v6,v7,v3,v8,v9,v2
    end
end)

function kernel_3558dfaaebed47c69fbd4de2da699f7e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_3558dfaaebed47c69fbd4de2da699f7e_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 12
# arguments: ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_nnz_count#83 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#58_alt#79, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G, ##D_new_new#58_nnz_count#83
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_af9f8da4326749248d89669244b64710_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v8 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            v8[v27,v24] <<min>>= (v26 + v1[v27,v25])
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v28 = 1:v10
            for v29 = 1:v13
                v9[] += !isequal(v8[v29,v28],Inf)
            end
        end
        return v2,v0,v8,v3,v4,v5,v6,v7,v1,v9
    end
end)

function kernel_af9f8da4326749248d89669244b64710(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_af9f8da4326749248d89669244b64710_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 13
# arguments: ##D_new_new#58_stored#96 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#58_stored#97 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_use_dense#92 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#58_to_sparse#98 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_to_sparse#98, ##D_new_new#58_use_dense#92, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
# reuses kernel_57bd966473a94491a0d1547a6cf1d939

# block kernel 14
# arguments: #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_use_dense#92 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_use_dense#92, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
# reuses kernel_d92556adf59a46bfbb6e109a848bdc09

# block kernel 15
# arguments: ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_use_dense#92 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_use_dense#92, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_2a5f63e443d6492e94218ee8e4e6c4fe_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            let v28 = v1[v27,v25]
                                if !isequal((v26 + v28),Inf)
                                    v9[v27,v24] <<min>>= (v26 + v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v9,v2,v0,v3,v4,v5,v6,v7,v8,v1
    end
end)

function kernel_2a5f63e443d6492e94218ee8e4e6c4fe(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_2a5f63e443d6492e94218ee8e4e6c4fe_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 16
# arguments: ##D_new_new#58_use_dense#92 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
# reuses kernel_14e195f8956b4b8a84dfe9f21218562a

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_5b9aeaa5cef944c4a5a9df7bfe0a0045_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_5b9aeaa5cef944c4a5a9df7bfe0a0045(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_5b9aeaa5cef944c4a5a9df7bfe0a0045_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 18
# arguments: #D_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#71 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#58_stored#72 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#58_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#57_est#74 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#57_use_dense#69 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, ##active#57_use_dense#69, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0a74829202c94a63baf292c006c58f3b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(min((v0[] * v1[]),(v2[] * v3[])),(finch_size(v4,0) * finch_size(v4,1)))
        v15[] := (v14[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v6,v7,v15,v8,v9,v10,v11,v4,v12,v13
    end
end)

function kernel_0a74829202c94a63baf292c006c58f3b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_0a74829202c94a63baf292c006c58f3b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 19
# arguments: #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#57_nnz_count#68 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G, ##active#57_nnz_count#68
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_7b3f8333ae83479e9d4c805dbef5dbed_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v10 .= 0
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            v9[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            v10[] += !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v0,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_7b3f8333ae83479e9d4c805dbef5dbed(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_7b3f8333ae83479e9d4c805dbef5dbed_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 20
# arguments: ##active#57_stored#75 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#57_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#57_use_dense#69 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_to_sparse#77 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, ##active#57_to_sparse#77, ##active#57_use_dense#69, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6c54edd8a2584cc8970e007b63050c6c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v3,v4,v5,v13,v12,v6,v7,v8,v9,v2,v10,v11
    end
end)

function kernel_6c54edd8a2584cc8970e007b63050c6c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_6c54edd8a2584cc8970e007b63050c6c_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 21
# arguments: #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_use_dense#69 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, ##active#57_use_dense#69, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_97054c0931d34ba48eb43de8cb8a578c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v0[v26,v25]
                    if !isequal(v27,Inf)
                        v10[v26,v25] <<Finch.initwrite(Inf)>>= v27
                    end
                end
            end
        end
        return v1,v2,v10,v3,v4,v5,v6,v7,v0,v8,v9
    end
end)

function kernel_97054c0931d34ba48eb43de8cb8a578c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_97054c0931d34ba48eb43de8cb8a578c_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 22
# arguments: #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_use_dense#69 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, ##active#57_use_dense#69, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_308d388becc040fd8f73fd896824addd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            if !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                                v10[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v10,v5,v0,v1,v6,v7,v8,v2,v9
    end
end)

function kernel_308d388becc040fd8f73fd896824addd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_308d388becc040fd8f73fd896824addd_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 23
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_df6a7779e7864024806ebd8ab150545c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_df6a7779e7864024806ebd8ab150545c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_df6a7779e7864024806ebd8ab150545c_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 24
# arguments: #D_stored#70 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#71 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#58_stored#72 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#58_stored#73 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#57_est#74 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#57_use_dense#69 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, ##active#57_use_dense#69, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
# reuses kernel_0a74829202c94a63baf292c006c58f3b

# block kernel 25
# arguments: ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#57_nnz_count#68 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G, ##active#57_nnz_count#68
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_899f47056f1d41728b71d9aabd9e71f5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v10 .= 0
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            v9[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            v10[] += !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v3,v4,v5,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_899f47056f1d41728b71d9aabd9e71f5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_899f47056f1d41728b71d9aabd9e71f5_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 26
# arguments: ##active#57_stored#75 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#57_stored#76 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#57_use_dense#69 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_to_sparse#77 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, ##active#57_to_sparse#77, ##active#57_use_dense#69, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
# reuses kernel_6c54edd8a2584cc8970e007b63050c6c

# block kernel 27
# arguments: #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_use_dense#69 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, ##active#57_use_dense#69, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
# reuses kernel_97054c0931d34ba48eb43de8cb8a578c

# block kernel 28
# arguments: ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_use_dense#69 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, ##active#57_use_dense#69, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_8e908c2c01144819a00c3af3c6695151_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            if !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                                v10[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v3,v10,v4,v5,v1,v6,v7,v8,v2,v9
    end
end)

function kernel_8e908c2c01144819a00c3af3c6695151(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_8e908c2c01144819a00c3af3c6695151_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 29
# arguments: ##active#57_use_dense#69 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#57_in_dense#67 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, ##active#57_in_dense#67, ##active#57_use_dense#69, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3621d7efff74414f986b4cc1ec44514f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_3621d7efff74414f986b4cc1ec44514f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_3621d7efff74414f986b4cc1ec44514f_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 30
# arguments: #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#57_in_dense#67 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#59 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, ##active#57_in_dense#67, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, #changed#59, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_36b9306073cf4d8aa419233be8b85c1e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,Inf)
                        v2[v27,v26] := v1[v27,v26]
                    end
                    v11[] |= !isequal(v28,Inf)
                end
            end
        end
        return v3,v4,v5,v6,v7,v2,v8,v9,v0,v11,v1,v10
    end
end)

function kernel_36b9306073cf4d8aa419233be8b85c1e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_36b9306073cf4d8aa419233be8b85c1e_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 31
# arguments: ##active#57_alt#64 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#56 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_alt#79 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#57_in_dense#67 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#58 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#87 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#94 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#57 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#59 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_alt#79, ##D_new_new#58_in_dense#82, ##active#57_alt#64, ##active#57_in_dense#67, #D_new_new#58, #D_prev#56, #G_stored#87, #G_stored#94, #active#57, #changed#59, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_531f0f87c0274c689fdaae7b1cb755d7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,Inf)
                        v2[v27,v26] := v1[v27,v26]
                    end
                    v11[] |= !isequal(v28,Inf)
                end
            end
        end
        return v3,v4,v0,v5,v6,v2,v7,v8,v9,v11,v1,v10
    end
end)

function kernel_531f0f87c0274c689fdaae7b1cb755d7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_531f0f87c0274c689fdaae7b1cb755d7_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 32
# arguments: ##active#57_in_dense#67 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#57_in_alt#78 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_in_dense#82, ##active#57_in_alt#78, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_251a44d4a6eb4874a14d6ee62c5fcdfe_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_251a44d4a6eb4874a14d6ee62c5fcdfe(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_251a44d4a6eb4874a14d6ee62c5fcdfe_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 33
# arguments: ##D_new_new#58_in_dense#82 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#58_in_alt#99 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#58_in_alt#99, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f7279b34a38d40aaaf8bef77cd9ba82a_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_f7279b34a38d40aaaf8bef77cd9ba82a(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_f7279b34a38d40aaaf8bef77cd9ba82a_scalars(glam_s_v0, v1, glam_s_v2)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_sssp(G, S)
    local _init_arg_54, _init_arg_55, D_new, D, _active_57, _D_prev_56, _init_arg_62, _init_arg_63, __active_57_nnz_count_68, _D_new_new_58, __D_new_new_58_nnz_count_83, _changed_59, _init_arg_65, _init_arg_66, __active_57_alt_64, __active_57_in_dense_67, _init_arg_80, _init_arg_81, __D_new_new_58_alt_79, __D_new_new_58_in_dense_82, _G_stored_87, _G_stored_94, __active_57_stored_85, __active_57_stored_86, __D_new_new_58_est_88, __D_new_new_58_use_dense_84, __D_new_new_58_stored_89, __D_new_new_58_stored_90, __D_new_new_58_to_sparse_91, ___active_57_alt_64_stored_93, __D_new_new_58_est_95, __D_new_new_58_use_dense_92, __D_new_new_58_stored_96, __D_new_new_58_stored_97, __D_new_new_58_to_sparse_98, _D_stored_70, _D_stored_71, __D_new_new_58_stored_72, __D_new_new_58_stored_73, __active_57_est_74, __active_57_use_dense_69, __active_57_stored_75, __active_57_stored_76, __active_57_to_sparse_77, __active_57_in_alt_78, __D_new_new_58_in_alt_99
    glam_args = (G, S, )
    _init_arg_54 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_55 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_54, _init_arg_55, G, S, ) = kernel_b734cb21634d443498f7304503808e98(S, G, _init_arg_54, _init_arg_55)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_54[]) * Int(_init_arg_55[]))), Int(_init_arg_55[])), Int(_init_arg_54[])))
    _init_arg_54 = glam_release!(_init_arg_54, glam_args)
    _init_arg_55 = glam_release!(_init_arg_55, glam_args)
    D = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    _active_57 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    _D_prev_56 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    _init_arg_62 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_63 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    __active_57_nnz_count_68 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_D_prev_56, _active_57, _init_arg_62, _init_arg_63, D, G, __active_57_nnz_count_68, ) = kernel_b07a6c00d11f4e9ab31f2cd918e52f56(S, D_new, G, D, _active_57, _D_prev_56, _init_arg_62, _init_arg_63, __active_57_nnz_count_68, finch_size(S, 0), finch_size(S, 1))
    D_new = glam_release!(D_new, glam_args)
    _D_new_new_58 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_62[]) * Int(_init_arg_63[]))), Int(_init_arg_63[])), Int(_init_arg_62[])))
    _init_arg_62 = glam_release!(_init_arg_62, glam_args)
    _init_arg_63 = glam_release!(_init_arg_63, glam_args)
    __D_new_new_58_nnz_count_83 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _changed_59 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_65 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_66 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_D_new_new_58, _D_prev_56, _active_57, _changed_59, _init_arg_65, _init_arg_66, D, G, ) = kernel_10da020780bf483aa713d1315dd13750(_active_57, _D_new_new_58, _D_prev_56, D, G, _changed_59, _init_arg_65, _init_arg_66)
    __active_57_alt_64 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_65[]) * Int(_init_arg_66[]))), Int(_init_arg_66[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_65[]) + 1)), zeros(Bool, Int(_init_arg_65[]) * Int(_init_arg_66[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_65[])))
    _init_arg_65 = glam_release!(_init_arg_65, glam_args)
    _init_arg_66 = glam_release!(_init_arg_66, glam_args)
    __active_57_in_dense_67 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_80 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_81 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__active_57_alt_64, __active_57_in_dense_67, _D_new_new_58, _D_prev_56, _active_57, _changed_59, _init_arg_80, _init_arg_81, D, G, ) = kernel_d9333655b9fc4ba6aef838f70805c4dc(_D_new_new_58, __active_57_alt_64, _D_prev_56, _active_57, _changed_59, D, G, __active_57_in_dense_67, _init_arg_80, _init_arg_81)
    __D_new_new_58_alt_79 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_80[]) * Int(_init_arg_81[]))), Int(_init_arg_81[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_80[]) + 1)), zeros(Bool, Int(_init_arg_80[]) * Int(_init_arg_81[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_80[])))
    _init_arg_80 = glam_release!(_init_arg_80, glam_args)
    _init_arg_81 = glam_release!(_init_arg_81, glam_args)
    __D_new_new_58_in_dense_82 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, __active_57_in_dense_67, _D_new_new_58, _D_prev_56, _active_57, _changed_59, D, G, ) = kernel_869f410dfb3f4490bb6c6d18dce78ec3(__D_new_new_58_alt_79, __active_57_alt_64, __active_57_in_dense_67, _D_new_new_58, _D_prev_56, _active_57, _changed_59, D, G, __D_new_new_58_in_dense_82)
    _G_stored_87 = glam_dimension_size(G, 1)
    _G_stored_94 = glam_dimension_size(G, 1)
    while _changed_59[]
        _changed_59 = glam_release!(_changed_59, glam_args)
        __D_new_new_58_in_dense_82 = glam_release!(__D_new_new_58_in_dense_82, glam_args)
        if __active_57_in_dense_67[]
            __active_57_in_dense_67 = glam_release!(__active_57_in_dense_67, glam_args)
            __active_57_stored_85 = glam_nnz(_active_57, __active_57_nnz_count_68, 0)
            __active_57_stored_86 = glam_nnz(_active_57, __active_57_nnz_count_68, 1)
            __D_new_new_58_est_88 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_58_use_dense_84 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_58_alt_79, __D_new_new_58_use_dense_84, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_08f69842da5d4bfbbceb07bf6d53127d(__active_57_stored_85, __active_57_stored_86, G, _G_stored_87, _D_new_new_58, __D_new_new_58_alt_79, __active_57_alt_64, _D_prev_56, _G_stored_94, _active_57, D, __D_new_new_58_est_88, __D_new_new_58_use_dense_84)
            __D_new_new_58_est_88 = glam_release!(__D_new_new_58_est_88, glam_args)
            __active_57_stored_85 = glam_release!(__active_57_stored_85, glam_args)
            __active_57_stored_86 = glam_release!(__active_57_stored_86, glam_args)
            if __D_new_new_58_use_dense_84[]
                __D_new_new_58_nnz_count_83 = glam_release!(__D_new_new_58_nnz_count_83, glam_args)
                _D_new_new_58 = glam_release!(_D_new_new_58, glam_args)
                _D_new_new_58 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_57, 0), finch_size(G, 1), ))
                __D_new_new_58_nnz_count_83 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_58_alt_79, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, __D_new_new_58_nnz_count_83, ) = kernel_4451c230eb87499a8a4135e125ad602c(_active_57, G, __D_new_new_58_alt_79, __active_57_alt_64, _D_prev_56, _G_stored_87, _G_stored_94, D, _D_new_new_58, __D_new_new_58_nnz_count_83, finch_size(_active_57, 0), finch_size(_active_57, 1), finch_size(G, 1))
                __D_new_new_58_use_dense_84 = glam_release!(__D_new_new_58_use_dense_84, glam_args)
                __D_new_new_58_stored_89 = glam_nnz(_D_new_new_58, __D_new_new_58_nnz_count_83, 0)
                __D_new_new_58_stored_90 = glam_nnz(_D_new_new_58, __D_new_new_58_nnz_count_83, 1)
                __D_new_new_58_use_dense_84 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_58_to_sparse_91 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_58_alt_79, __D_new_new_58_to_sparse_91, __D_new_new_58_use_dense_84, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_57bd966473a94491a0d1547a6cf1d939(__D_new_new_58_stored_89, __D_new_new_58_stored_90, _D_new_new_58, __D_new_new_58_alt_79, __active_57_alt_64, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, __D_new_new_58_use_dense_84, __D_new_new_58_to_sparse_91)
                __D_new_new_58_stored_89 = glam_release!(__D_new_new_58_stored_89, glam_args)
                __D_new_new_58_stored_90 = glam_release!(__D_new_new_58_stored_90, glam_args)
                if __D_new_new_58_to_sparse_91[]
                    __D_new_new_58_to_sparse_91 = glam_release!(__D_new_new_58_to_sparse_91, glam_args)
                    __D_new_new_58_alt_79 = glam_release!(__D_new_new_58_alt_79, glam_args)
                    __D_new_new_58_alt_79 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_58, 0), finch_size(_D_new_new_58, 1), ))
                    (__D_new_new_58_alt_79, __D_new_new_58_use_dense_84, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_d92556adf59a46bfbb6e109a848bdc09(_D_new_new_58, __D_new_new_58_use_dense_84, __active_57_alt_64, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, __D_new_new_58_alt_79, finch_size(_D_new_new_58, 0), finch_size(_D_new_new_58, 1))
                else
                    __D_new_new_58_to_sparse_91 = glam_release!(__D_new_new_58_to_sparse_91, glam_args)
                end
            else
                __D_new_new_58_alt_79 = glam_release!(__D_new_new_58_alt_79, glam_args)
                __D_new_new_58_alt_79 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_57, 0), finch_size(G, 1), ))
                (__D_new_new_58_alt_79, __D_new_new_58_use_dense_84, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_49957f599f964884b3b8689ac437eaa4(_active_57, G, __D_new_new_58_use_dense_84, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, D, __D_new_new_58_alt_79, finch_size(_active_57, 0), finch_size(_active_57, 1), finch_size(G, 1))
            end
            __D_new_new_58_in_dense_82 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_14e195f8956b4b8a84dfe9f21218562a(__D_new_new_58_use_dense_84, __D_new_new_58_alt_79, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, __D_new_new_58_in_dense_82)
            __D_new_new_58_use_dense_84 = glam_release!(__D_new_new_58_use_dense_84, glam_args)
        else
            __active_57_in_dense_67 = glam_release!(__active_57_in_dense_67, glam_args)
            ___active_57_alt_64_stored_93 = glam_dimension_size(__active_57_alt_64, 1)
            __D_new_new_58_est_95 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_58_use_dense_92 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_58_alt_79, __D_new_new_58_use_dense_92, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_3558dfaaebed47c69fbd4de2da699f7e(__active_57_alt_64, ___active_57_alt_64_stored_93, G, _G_stored_94, _D_new_new_58, __D_new_new_58_alt_79, _D_prev_56, _G_stored_87, _active_57, D, __D_new_new_58_est_95, __D_new_new_58_use_dense_92)
            ___active_57_alt_64_stored_93 = glam_release!(___active_57_alt_64_stored_93, glam_args)
            __D_new_new_58_est_95 = glam_release!(__D_new_new_58_est_95, glam_args)
            if __D_new_new_58_use_dense_92[]
                __D_new_new_58_nnz_count_83 = glam_release!(__D_new_new_58_nnz_count_83, glam_args)
                _D_new_new_58 = glam_release!(_D_new_new_58, glam_args)
                _D_new_new_58 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_57_alt_64, 0), finch_size(G, 1), ))
                __D_new_new_58_nnz_count_83 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_58_alt_79, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, __D_new_new_58_nnz_count_83, ) = kernel_af9f8da4326749248d89669244b64710(__active_57_alt_64, G, __D_new_new_58_alt_79, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, _D_new_new_58, __D_new_new_58_nnz_count_83, finch_size(__active_57_alt_64, 0), finch_size(__active_57_alt_64, 1), finch_size(G, 1))
                __D_new_new_58_use_dense_92 = glam_release!(__D_new_new_58_use_dense_92, glam_args)
                __D_new_new_58_stored_96 = glam_nnz(_D_new_new_58, __D_new_new_58_nnz_count_83, 0)
                __D_new_new_58_stored_97 = glam_nnz(_D_new_new_58, __D_new_new_58_nnz_count_83, 1)
                __D_new_new_58_use_dense_92 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_58_to_sparse_98 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_58_alt_79, __D_new_new_58_to_sparse_98, __D_new_new_58_use_dense_92, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_57bd966473a94491a0d1547a6cf1d939(__D_new_new_58_stored_96, __D_new_new_58_stored_97, _D_new_new_58, __D_new_new_58_alt_79, __active_57_alt_64, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, __D_new_new_58_use_dense_92, __D_new_new_58_to_sparse_98)
                __D_new_new_58_stored_96 = glam_release!(__D_new_new_58_stored_96, glam_args)
                __D_new_new_58_stored_97 = glam_release!(__D_new_new_58_stored_97, glam_args)
                if __D_new_new_58_to_sparse_98[]
                    __D_new_new_58_to_sparse_98 = glam_release!(__D_new_new_58_to_sparse_98, glam_args)
                    __D_new_new_58_alt_79 = glam_release!(__D_new_new_58_alt_79, glam_args)
                    __D_new_new_58_alt_79 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_58, 0), finch_size(_D_new_new_58, 1), ))
                    (__D_new_new_58_alt_79, __D_new_new_58_use_dense_92, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_d92556adf59a46bfbb6e109a848bdc09(_D_new_new_58, __D_new_new_58_use_dense_92, __active_57_alt_64, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, __D_new_new_58_alt_79, finch_size(_D_new_new_58, 0), finch_size(_D_new_new_58, 1))
                else
                    __D_new_new_58_to_sparse_98 = glam_release!(__D_new_new_58_to_sparse_98, glam_args)
                end
            else
                __D_new_new_58_alt_79 = glam_release!(__D_new_new_58_alt_79, glam_args)
                __D_new_new_58_alt_79 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_57_alt_64, 0), finch_size(G, 1), ))
                (__D_new_new_58_alt_79, __D_new_new_58_use_dense_92, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_2a5f63e443d6492e94218ee8e4e6c4fe(__active_57_alt_64, G, __D_new_new_58_use_dense_92, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, __D_new_new_58_alt_79, finch_size(__active_57_alt_64, 0), finch_size(__active_57_alt_64, 1), finch_size(G, 1))
            end
            __D_new_new_58_in_dense_82 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_14e195f8956b4b8a84dfe9f21218562a(__D_new_new_58_use_dense_92, __D_new_new_58_alt_79, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, __D_new_new_58_in_dense_82)
            __D_new_new_58_use_dense_92 = glam_release!(__D_new_new_58_use_dense_92, glam_args)
        end
        if __D_new_new_58_in_dense_82[]
            (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_5b9aeaa5cef944c4a5a9df7bfe0a0045(D, _D_new_new_58, __D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, G, finch_size(D, 0), finch_size(D, 1))
            _D_stored_70 = glam_dimension_size(D, 0)
            _D_stored_71 = glam_dimension_size(D, 1)
            __D_new_new_58_stored_72 = glam_nnz(_D_new_new_58, __D_new_new_58_nnz_count_83, 0)
            __D_new_new_58_stored_73 = glam_nnz(_D_new_new_58, __D_new_new_58_nnz_count_83, 1)
            __active_57_est_74 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_57_use_dense_69 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, __active_57_use_dense_69, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_0a74829202c94a63baf292c006c58f3b(_D_stored_70, _D_stored_71, __D_new_new_58_stored_72, __D_new_new_58_stored_73, _active_57, __D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, D, G, __active_57_est_74, __active_57_use_dense_69)
            __D_new_new_58_stored_72 = glam_release!(__D_new_new_58_stored_72, glam_args)
            __D_new_new_58_stored_73 = glam_release!(__D_new_new_58_stored_73, glam_args)
            __active_57_est_74 = glam_release!(__active_57_est_74, glam_args)
            _D_stored_70 = glam_release!(_D_stored_70, glam_args)
            _D_stored_71 = glam_release!(_D_stored_71, glam_args)
            if __active_57_use_dense_69[]
                __active_57_nnz_count_68 = glam_release!(__active_57_nnz_count_68, glam_args)
                _active_57 = glam_release!(_active_57, glam_args)
                _active_57 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_D_new_new_58, 0), finch_size(_D_new_new_58, 1), ))
                __active_57_nnz_count_68 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, __active_57_nnz_count_68, ) = kernel_7b3f8333ae83479e9d4c805dbef5dbed(_D_new_new_58, _D_prev_56, D, __D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, _G_stored_87, _G_stored_94, G, _active_57, __active_57_nnz_count_68, finch_size(_D_new_new_58, 0), finch_size(_D_new_new_58, 1))
                __active_57_use_dense_69 = glam_release!(__active_57_use_dense_69, glam_args)
                __active_57_stored_75 = glam_nnz(_active_57, __active_57_nnz_count_68, 0)
                __active_57_stored_76 = glam_nnz(_active_57, __active_57_nnz_count_68, 1)
                __active_57_use_dense_69 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_57_to_sparse_77 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, __active_57_to_sparse_77, __active_57_use_dense_69, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_6c54edd8a2584cc8970e007b63050c6c(__active_57_stored_75, __active_57_stored_76, _active_57, __D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, D, G, __active_57_use_dense_69, __active_57_to_sparse_77)
                __active_57_stored_75 = glam_release!(__active_57_stored_75, glam_args)
                __active_57_stored_76 = glam_release!(__active_57_stored_76, glam_args)
                if __active_57_to_sparse_77[]
                    __active_57_to_sparse_77 = glam_release!(__active_57_to_sparse_77, glam_args)
                    __active_57_alt_64 = glam_release!(__active_57_alt_64, glam_args)
                    __active_57_alt_64 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_57, 0), finch_size(_active_57, 1), ))
                    (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, __active_57_use_dense_69, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_97054c0931d34ba48eb43de8cb8a578c(_active_57, __D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_use_dense_69, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, D, G, __active_57_alt_64, finch_size(_active_57, 0), finch_size(_active_57, 1))
                else
                    __active_57_to_sparse_77 = glam_release!(__active_57_to_sparse_77, glam_args)
                end
            else
                __active_57_alt_64 = glam_release!(__active_57_alt_64, glam_args)
                __active_57_alt_64 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_58, 0), finch_size(_D_new_new_58, 1), ))
                (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, __active_57_use_dense_69, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_308d388becc040fd8f73fd896824addd(_D_new_new_58, _D_prev_56, D, __D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_use_dense_69, _G_stored_87, _G_stored_94, _active_57, G, __active_57_alt_64, finch_size(_D_new_new_58, 0), finch_size(_D_new_new_58, 1))
            end
        else
            (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_df6a7779e7864024806ebd8ab150545c(D, __D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, G, finch_size(D, 0), finch_size(D, 1))
            _D_stored_70 = glam_dimension_size(D, 0)
            _D_stored_71 = glam_dimension_size(D, 1)
            __D_new_new_58_stored_72 = glam_dimension_size(__D_new_new_58_alt_79, 0)
            __D_new_new_58_stored_73 = glam_dimension_size(__D_new_new_58_alt_79, 1)
            __active_57_est_74 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_57_use_dense_69 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, __active_57_use_dense_69, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_0a74829202c94a63baf292c006c58f3b(_D_stored_70, _D_stored_71, __D_new_new_58_stored_72, __D_new_new_58_stored_73, _active_57, __D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, D, G, __active_57_est_74, __active_57_use_dense_69)
            __D_new_new_58_stored_72 = glam_release!(__D_new_new_58_stored_72, glam_args)
            __D_new_new_58_stored_73 = glam_release!(__D_new_new_58_stored_73, glam_args)
            __active_57_est_74 = glam_release!(__active_57_est_74, glam_args)
            _D_stored_70 = glam_release!(_D_stored_70, glam_args)
            _D_stored_71 = glam_release!(_D_stored_71, glam_args)
            if __active_57_use_dense_69[]
                __active_57_nnz_count_68 = glam_release!(__active_57_nnz_count_68, glam_args)
                _active_57 = glam_release!(_active_57, glam_args)
                _active_57 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__D_new_new_58_alt_79, 0), finch_size(__D_new_new_58_alt_79, 1), ))
                __active_57_nnz_count_68 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, __active_57_nnz_count_68, ) = kernel_899f47056f1d41728b71d9aabd9e71f5(__D_new_new_58_alt_79, _D_prev_56, D, __D_new_new_58_in_dense_82, __active_57_alt_64, _D_new_new_58, _G_stored_87, _G_stored_94, G, _active_57, __active_57_nnz_count_68, finch_size(__D_new_new_58_alt_79, 0), finch_size(__D_new_new_58_alt_79, 1))
                __active_57_use_dense_69 = glam_release!(__active_57_use_dense_69, glam_args)
                __active_57_stored_75 = glam_nnz(_active_57, __active_57_nnz_count_68, 0)
                __active_57_stored_76 = glam_nnz(_active_57, __active_57_nnz_count_68, 1)
                __active_57_use_dense_69 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_57_to_sparse_77 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, __active_57_to_sparse_77, __active_57_use_dense_69, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_6c54edd8a2584cc8970e007b63050c6c(__active_57_stored_75, __active_57_stored_76, _active_57, __D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, D, G, __active_57_use_dense_69, __active_57_to_sparse_77)
                __active_57_stored_75 = glam_release!(__active_57_stored_75, glam_args)
                __active_57_stored_76 = glam_release!(__active_57_stored_76, glam_args)
                if __active_57_to_sparse_77[]
                    __active_57_to_sparse_77 = glam_release!(__active_57_to_sparse_77, glam_args)
                    __active_57_alt_64 = glam_release!(__active_57_alt_64, glam_args)
                    __active_57_alt_64 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_57, 0), finch_size(_active_57, 1), ))
                    (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, __active_57_use_dense_69, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_97054c0931d34ba48eb43de8cb8a578c(_active_57, __D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_use_dense_69, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, D, G, __active_57_alt_64, finch_size(_active_57, 0), finch_size(_active_57, 1))
                else
                    __active_57_to_sparse_77 = glam_release!(__active_57_to_sparse_77, glam_args)
                end
            else
                __active_57_alt_64 = glam_release!(__active_57_alt_64, glam_args)
                __active_57_alt_64 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__D_new_new_58_alt_79, 0), finch_size(__D_new_new_58_alt_79, 1), ))
                (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, __active_57_use_dense_69, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_8e908c2c01144819a00c3af3c6695151(__D_new_new_58_alt_79, _D_prev_56, D, __D_new_new_58_in_dense_82, __active_57_use_dense_69, _D_new_new_58, _G_stored_87, _G_stored_94, _active_57, G, __active_57_alt_64, finch_size(__D_new_new_58_alt_79, 0), finch_size(__D_new_new_58_alt_79, 1))
            end
        end
        __active_57_in_dense_67 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, __active_57_in_dense_67, __active_57_use_dense_69, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, ) = kernel_3621d7efff74414f986b4cc1ec44514f(__active_57_use_dense_69, __D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, D, G, __active_57_in_dense_67)
        if __active_57_use_dense_69[]
            __active_57_use_dense_69 = glam_release!(__active_57_use_dense_69, glam_args)
            _changed_59 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, __active_57_in_dense_67, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, _changed_59, D, G, ) = kernel_36b9306073cf4d8aa419233be8b85c1e(_active_57, D, _D_prev_56, __D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, __active_57_in_dense_67, _D_new_new_58, _G_stored_87, _G_stored_94, G, _changed_59, finch_size(_active_57, 0), finch_size(_active_57, 1))
        else
            __active_57_use_dense_69 = glam_release!(__active_57_use_dense_69, glam_args)
            _changed_59 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_alt_64, __active_57_in_dense_67, _D_new_new_58, _D_prev_56, _G_stored_87, _G_stored_94, _active_57, _changed_59, D, G, ) = kernel_531f0f87c0274c689fdaae7b1cb755d7(__active_57_alt_64, D, _D_prev_56, __D_new_new_58_alt_79, __D_new_new_58_in_dense_82, __active_57_in_dense_67, _D_new_new_58, _G_stored_87, _G_stored_94, _active_57, G, _changed_59, finch_size(__active_57_alt_64, 0), finch_size(__active_57_alt_64, 1))
        end
    end
    _changed_59 = glam_release!(_changed_59, glam_args)
    __active_57_in_alt_78 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_58_in_dense_82, __active_57_in_alt_78, D, ) = kernel_251a44d4a6eb4874a14d6ee62c5fcdfe(__active_57_in_dense_67, __D_new_new_58_in_dense_82, D, __active_57_in_alt_78)
    __D_new_new_58_alt_79 = glam_release!(__D_new_new_58_alt_79, glam_args)
    __D_new_new_58_nnz_count_83 = glam_release!(__D_new_new_58_nnz_count_83, glam_args)
    __active_57_alt_64 = glam_release!(__active_57_alt_64, glam_args)
    __active_57_in_dense_67 = glam_release!(__active_57_in_dense_67, glam_args)
    __active_57_nnz_count_68 = glam_release!(__active_57_nnz_count_68, glam_args)
    _D_new_new_58 = glam_release!(_D_new_new_58, glam_args)
    _D_prev_56 = glam_release!(_D_prev_56, glam_args)
    _G_stored_87 = glam_release!(_G_stored_87, glam_args)
    _G_stored_94 = glam_release!(_G_stored_94, glam_args)
    _active_57 = glam_release!(_active_57, glam_args)
    if __active_57_in_alt_78[]
        __active_57_in_alt_78 = glam_release!(__active_57_in_alt_78, glam_args)
    else
        __active_57_in_alt_78 = glam_release!(__active_57_in_alt_78, glam_args)
    end
    __D_new_new_58_in_alt_99 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_58_in_alt_99, D, ) = kernel_f7279b34a38d40aaaf8bef77cd9ba82a(__D_new_new_58_in_dense_82, D, __D_new_new_58_in_alt_99)
    __D_new_new_58_in_dense_82 = glam_release!(__D_new_new_58_in_dense_82, glam_args)
    if __D_new_new_58_in_alt_99[]
        __D_new_new_58_in_alt_99 = glam_release!(__D_new_new_58_in_alt_99, glam_args)
    else
        __D_new_new_58_in_alt_99 = glam_release!(__D_new_new_58_in_alt_99, glam_args)
    end
    return (D, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = multi_source_sssp(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
