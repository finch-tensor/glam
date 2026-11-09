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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#4 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#4, G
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #init_arg#6 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#6, G, frontier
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#15 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#8, #init_arg#15, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#17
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
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_516832e1b8b74ac68ba3e0029a04aeab_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v3 .= 0
        for v16 = 1:v10
            for v17 = 1:v11
                v3[v16] += v0[v17,v16]
            end
        end
        v4 .= false
        v9 .= 0
        for v18 = 1:v10
            let v19 = v3[v18]
                v4[v18] <<Finch.initwrite(false)>>= (v19 > 0)
                v9[] += !isequal((v19 > 0),false)
            end
        end
        v5 .= 0
        for v20 = 1:v10
            v5[] += v4[v20]
        end
        v6[] := 0
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v5[] > 0)
        v8[] := finch_size(v4,0)
        return v7,v8,v0,v1,v3,v2,v6,v4,v5,v9
    end
end)

function kernel_516832e1b8b74ac68ba3e0029a04aeab(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_516832e1b8b74ac68ba3e0029a04aeab_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #condition#8 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#29 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#8, #init_arg#29, #remaining_alt#14, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_b308f330b7ad49a8900514c1522869d9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := finch_size(v0,0)
        return v1,v9,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_b308f330b7ad49a8900514c1522869d9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_b308f330b7ad49a8900514c1522869d9_scalars(v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 4
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#9, #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_ed99fef7c9c84c578fc88f44f320d9a8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v0[] += 1
        v8 .= false
        for v21 = 1:v13
            let v22 = v1[v21]
                if !isequal(isequal(v22,v0[]),false)
                    v8[v21] <<Finch.initwrite(false)>>= isequal(v22,v0[])
                end
            end
        end
        v9 .= 0
        for v23 = 1:v13
            v9[] += v8[v23]
        end
        for v24 = 1:v14
            if v2[v24]
                v3[v24] := v0[]
            end
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        v11[] := true
        v12[] := false
        return v10,v4,v12,v5,v11,v6,v3,v1,v8,v9,v0,v2,v7
    end
end)

function kernel_ed99fef7c9c84c578fc88f44f320d9a8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_ed99fef7c9c84c578fc88f44f320d9a8_scalars(glam_s_v0, v1, v2, v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 5
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_22b1358c219d41d7bac13faf0b936101_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_22b1358c219d41d7bac13faf0b936101(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_22b1358c219d41d7bac13faf0b936101_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: #remaining_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e1df95206c1142729e2b9dc1925a8249_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min(min(v0[],max(finch_size(v1,0),1)),finch_size(v2,0))
        v12[] := (v11[] > (0.04 * finch_size(v2,0)))
        return v1,v3,v4,v12,v5,v6,v7,v8,v9,v2,v10
    end
end)

function kernel_e1df95206c1142729e2b9dc1925a8249(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_e1df95206c1142729e2b9dc1925a8249_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_delta#281 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_c2a4bb41a7ae4d0da4f4a2bb89a65c1d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += Finch.and(v0[v20],v1[v20])
        end
        v10[] += -(v11[])
        for v21 = 1:v12
            v0[v21] &= !(v1[v21])
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10
    end
end)

function kernel_c2a4bb41a7ae4d0da4f4a2bb89a65c1d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_c2a4bb41a7ae4d0da4f4a2bb89a65c1d_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 8
# arguments: #remaining_stored#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_to_sparse#22, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_9103236670134ea0aa29ffb8cfa38b11_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * finch_size(v1,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v3,v4,v12,v11,v5,v6,v7,v8,v9,v1,v10
    end
end)

function kernel_9103236670134ea0aa29ffb8cfa38b11(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_9103236670134ea0aa29ffb8cfa38b11_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 9
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_0f31c2130cc844f69fdd0b3ac48be67b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            let v20 = v0[v19]
                if !isequal(v20,false)
                    v10[v19] <<Finch.initwrite(false)>>= v20
                end
            end
        end
        return v1,v2,v10,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_0f31c2130cc844f69fdd0b3ac48be67b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_0f31c2130cc844f69fdd0b3ac48be67b_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 10
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_4df6f07b2ce648b7aa3216ec070ec7ef_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            let v20 = v1[v19]
                let v21 = v0[v19]
                    if !isequal(Finch.and(v21,!(v20)),false)
                        v10[v19] <<Finch.initwrite(false)>>= Finch.and(v21,!(v20))
                    end
                end
            end
        end
        return v1,v2,v10,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_4df6f07b2ce648b7aa3216ec070ec7ef(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_4df6f07b2ce648b7aa3216ec070ec7ef_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 11
# arguments: ##remaining_alt#14_stored#23 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_e1df95206c1142729e2b9dc1925a8249

# block kernel 12
# arguments: #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_fbd753a51d2f4530ba58a61588ce5ab6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        v10 .= 0
        for v19 = 1:v11
            let v20 = v1[v19]
                let v21 = v0[v19]
                    v9[v19] <<Finch.initwrite(false)>>= Finch.and(v21,!(v20))
                    v10[] += !isequal(Finch.and(v21,!(v20)),false)
                end
            end
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v9,v8,v10
    end
end)

function kernel_fbd753a51d2f4530ba58a61588ce5ab6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_fbd753a51d2f4530ba58a61588ce5ab6_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 13
# arguments: #remaining_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#26 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_to_sparse#26, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_9103236670134ea0aa29ffb8cfa38b11

# block kernel 14
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_0f31c2130cc844f69fdd0b3ac48be67b

# block kernel 15
# arguments: #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_eaac17b9d25c4dea9afedef81a54fd2b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v19 = 1:v11
            v0[v19] &= !(v1[v19])
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_eaac17b9d25c4dea9afedef81a54fd2b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_eaac17b9d25c4dea9afedef81a54fd2b_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 16
# arguments: #remaining_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_stored#42 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8626662daaf14f919c05567ad9420136_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min(min(v0[],max((finch_size(v1,0) - v2[]),1)),finch_size(v3,0))
        v13[] := (v12[] > (0.04 * finch_size(v3,0)))
        return v4,v5,v6,v13,v7,v8,v9,v1,v10,v3,v11
    end
end)

function kernel_8626662daaf14f919c05567ad9420136(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_8626662daaf14f919c05567ad9420136_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 17
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_delta#609 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_e56cf79b48d148eea168352c229c4231_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += Finch.and(v0[v20],v1[v20])
        end
        v10[] += -(v11[])
        for v21 = 1:v12
            v0[v21] &= !(v1[v21])
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v0,v9,v10
    end
end)

function kernel_e56cf79b48d148eea168352c229c4231(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_e56cf79b48d148eea168352c229c4231_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 18
# arguments: #remaining_stored#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#22 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_to_sparse#22, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_9103236670134ea0aa29ffb8cfa38b11

# block kernel 19
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_0f31c2130cc844f69fdd0b3ac48be67b

# block kernel 20
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_6e33dfe8f8414163a192ef3235127bc5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            let v20 = v1[v19]
                let v21 = v0[v19]
                    if !isequal(Finch.and(v21,!(v20)),false)
                        v10[v19] <<Finch.initwrite(false)>>= Finch.and(v21,!(v20))
                    end
                end
            end
        end
        return v2,v3,v10,v4,v5,v6,v7,v1,v8,v0,v9
    end
end)

function kernel_6e33dfe8f8414163a192ef3235127bc5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_6e33dfe8f8414163a192ef3235127bc5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 21
# arguments: ##remaining_alt#14_stored#23 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_stored#42 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#24 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_8626662daaf14f919c05567ad9420136

# block kernel 22
# arguments: #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_b50b3ed0fec94f90a2e886831f996301_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        v10 .= 0
        for v19 = 1:v11
            let v20 = v1[v19]
                let v21 = v0[v19]
                    v9[v19] <<Finch.initwrite(false)>>= Finch.and(v21,!(v20))
                    v10[] += !isequal(Finch.and(v21,!(v20)),false)
                end
            end
        end
        return v2,v3,v0,v4,v5,v6,v1,v7,v9,v8,v10
    end
end)

function kernel_b50b3ed0fec94f90a2e886831f996301(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_b50b3ed0fec94f90a2e886831f996301_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 23
# arguments: #remaining_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#26 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_to_sparse#26, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_9103236670134ea0aa29ffb8cfa38b11

# block kernel 24
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_0f31c2130cc844f69fdd0b3ac48be67b

# block kernel 25
# arguments: #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_4c5a967f73ec4dca814f0a01f6b47149_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v19 = 1:v11
            v0[v19] &= !(v1[v19])
        end
        return v2,v3,v0,v4,v5,v6,v7,v1,v8,v9,v10
    end
end)

function kernel_4c5a967f73ec4dca814f0a01f6b47149(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_4c5a967f73ec4dca814f0a01f6b47149_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 26
# arguments: #remaining_use_dense#18 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_in_dense#16, #remaining_use_dense#18, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_9c00bbbdde0e40bba8569d3957425967_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_9c00bbbdde0e40bba8569d3957425967(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_9c00bbbdde0e40bba8569d3957425967_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 27
# arguments: #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#28, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_955bf4d43dea4a1685beba853d4f4739_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= 0
        for v20 = 1:v11
            let v21 = v0[v20]
                if !isequal(v21,false)
                    for v22 = 1:v13
                        v10[v22] += Finch.and(Finch.and(v21,v1[v22,v20]),v2[v22])
                    end
                end
            end
        end
        return v0,v3,v4,v1,v5,v6,v10,v7,v8,v2,v9
    end
end)

function kernel_955bf4d43dea4a1685beba853d4f4739(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_955bf4d43dea4a1685beba853d4f4739_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 28
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#28, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_8b998e697fea48128cc1f8c239ec2f50_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= 0
        for v20 = 1:v11
            let v21 = v0[v20]
                if !isequal(v21,false)
                    for v22 = 1:v13
                        v10[v22] += Finch.and(Finch.and(v21,v1[v22,v20]),v2[v22])
                    end
                end
            end
        end
        return v3,v4,v5,v1,v6,v7,v10,v0,v8,v2,v9
    end
end)

function kernel_8b998e697fea48128cc1f8c239ec2f50(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_8b998e697fea48128cc1f8c239ec2f50_scalars(v0, v1, v2, v3, v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 29
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#1 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #semiring_operand#12 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True)))
# produces: #frontier_alt#28, #remaining_alt#14, #remaining_in_dense#16, #semiring_operand#12, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_4dd800981bca4ebe83454873858aa4c8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= 0
        for v24 = 1:v13
            v11[v24] <<Finch.initwrite(0)>>= ifelse(v0[v24],(v1[v24] - v2[v24]),0)
        end
        for v25 = 1:v13
            v12[v25] := (v11[v25] <= v3[])
        end
        return v4,v5,v6,v12,v7,v8,v11,v9,v3,v0,v10
    end
end)

function kernel_4dd800981bca4ebe83454873858aa4c8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_4dd800981bca4ebe83454873858aa4c8_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12, v13)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 30
# arguments: #semiring_operand#12 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #remaining_stored#33 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_est#34 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_use_dense#32, #remaining_alt#14, #remaining_in_dense#16, #semiring_operand#12, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d2aa28198e3446e49331e540ddab3687_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min(max(min(finch_size(v0,0),v1[]),1),finch_size(v2,0))
        v13[] := (v12[] > (0.04 * finch_size(v2,0)))
        return v2,v13,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_d2aa28198e3446e49331e540ddab3687(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_d2aa28198e3446e49331e540ddab3687_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 31
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #semiring_operand#12 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#28_nnz_count#31 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, k, remaining, remaining_count, ##frontier_alt#28_nnz_count#31
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_3110c42e152642a0a3abf9b07f5d79a4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        v11 .= 0
        for v21 = 1:v12
            let v22 = v1[v21]
                let v23 = v0[v21]
                    v10[v21] <<Finch.initwrite(false)>>= Finch.and(v23,v22)
                    v11[] += !isequal(Finch.and(v23,v22),false)
                end
            end
        end
        return v10,v2,v3,v4,v5,v6,v7,v8,v0,v9,v11
    end
end)

function kernel_3110c42e152642a0a3abf9b07f5d79a4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_3110c42e152642a0a3abf9b07f5d79a4_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 32
# arguments: ##frontier_alt#28_stored#35 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#36 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_to_sparse#36, #frontier_use_dense#32, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_26074adfa3674221a131d0c768d3f3df_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * finch_size(v1,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v1,v12,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_26074adfa3674221a131d0c768d3f3df(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_26074adfa3674221a131d0c768d3f3df_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 33
# arguments: #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28, #frontier_use_dense#32, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_0b7e90bfe3f24e259efe482ed757d1e5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            let v20 = v0[v19]
                if !isequal(v20,false)
                    v10[v19] <<Finch.initwrite(false)>>= v20
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v10,v7,v8,v9
    end
end)

function kernel_0b7e90bfe3f24e259efe482ed757d1e5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_0b7e90bfe3f24e259efe482ed757d1e5_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 34
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #semiring_operand#12 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28, #frontier_use_dense#32, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_73c555cd37784cb38d2b243e65304c60_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            let v22 = v1[v21]
                let v23 = v0[v21]
                    if !isequal(Finch.and(v23,v22),false)
                        v11[v21] <<Finch.initwrite(false)>>= Finch.and(v23,v22)
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v11,v9,v0,v10
    end
end)

function kernel_73c555cd37784cb38d2b243e65304c60(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_73c555cd37784cb38d2b243e65304c60_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 35
# arguments: #frontier_use_dense#32 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8e2c76677af347c791d63a603a9c1ed7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_8e2c76677af347c791d63a603a9c1ed7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_8e2c76677af347c791d63a603a9c1ed7_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 36
# arguments: #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#28, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_94dc0099b11c4c6fa6d6e5d93bf10d80_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= 0
        for v20 = 1:v11
            let v21 = v0[v20]
                if !isequal(v21,false)
                    for v22 = 1:v13
                        v10[v22] += Finch.and(Finch.and(v21,v1[v22,v20]),v2[Finch.follow(v22)])
                    end
                end
            end
        end
        return v0,v2,v3,v1,v4,v5,v10,v6,v7,v8,v9
    end
end)

function kernel_94dc0099b11c4c6fa6d6e5d93bf10d80(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_94dc0099b11c4c6fa6d6e5d93bf10d80_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 37
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: #frontier_alt#28, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_a10f1941358a4088b8ed17a2687bdbfb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v10 .= 0
        for v20 = 1:v11
            let v21 = v0[v20]
                if !isequal(v21,false)
                    for v22 = 1:v13
                        v10[v22] += Finch.and(Finch.and(v21,v1[v22,v20]),v2[Finch.follow(v22)])
                    end
                end
            end
        end
        return v3,v2,v4,v1,v5,v6,v10,v0,v7,v8,v9
    end
end)

function kernel_a10f1941358a4088b8ed17a2687bdbfb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_a10f1941358a4088b8ed17a2687bdbfb_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 38
# arguments: #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#1 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #semiring_operand#12 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True)))
# produces: #frontier_alt#28, #remaining_alt#14, #remaining_in_dense#16, #semiring_operand#12, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_f928eeb6f7f340c58a3ae6d5f3ab8bb1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= 0
        for v24 = 1:v13
            v11[v24] <<Finch.initwrite(0)>>= ifelse(v0[v24],(v1[v24] - v2[v24]),0)
        end
        for v25 = 1:v13
            v12[v25] := (v11[v25] <= v3[])
        end
        return v4,v0,v5,v12,v6,v7,v11,v8,v3,v9,v10
    end
end)

function kernel_f928eeb6f7f340c58a3ae6d5f3ab8bb1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_f928eeb6f7f340c58a3ae6d5f3ab8bb1_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 39
# arguments: #semiring_operand#12 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##remaining_alt#14_stored#38 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_est#39 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#37 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_use_dense#37, #remaining_alt#14, #remaining_in_dense#16, #semiring_operand#12, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_d2aa28198e3446e49331e540ddab3687

# block kernel 40
# arguments: #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #semiring_operand#12 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#28_nnz_count#31 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, k, remaining, remaining_count, ##frontier_alt#28_nnz_count#31
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_3105bc58253f47208d8777b916449a1d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        v11 .= 0
        for v21 = 1:v12
            let v22 = v1[v21]
                let v23 = v0[v21]
                    v10[v21] <<Finch.initwrite(false)>>= Finch.and(v23,v22)
                    v11[] += !isequal(Finch.and(v23,v22),false)
                end
            end
        end
        return v10,v0,v2,v3,v4,v5,v6,v7,v8,v9,v11
    end
end)

function kernel_3105bc58253f47208d8777b916449a1d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_3105bc58253f47208d8777b916449a1d_scalars(v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 41
# arguments: ##frontier_alt#28_stored#40 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#37 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#41 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_to_sparse#41, #frontier_use_dense#37, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_26074adfa3674221a131d0c768d3f3df

# block kernel 42
# arguments: #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#37 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28, #frontier_use_dense#37, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_0b7e90bfe3f24e259efe482ed757d1e5

# block kernel 43
# arguments: #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #semiring_operand#12 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#37 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: #frontier_alt#28, #frontier_use_dense#37, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_170e099f84214ba48e278c894532dee9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v21 = 1:v12
            let v22 = v1[v21]
                let v23 = v0[v21]
                    if !isequal(Finch.and(v23,v22),false)
                        v11[v21] <<Finch.initwrite(false)>>= Finch.and(v23,v22)
                    end
                end
            end
        end
        return v2,v3,v0,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

function kernel_170e099f84214ba48e278c894532dee9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_170e099f84214ba48e278c894532dee9_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 44
# arguments: #frontier_use_dense#37 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_8e2c76677af347c791d63a603a9c1ed7

# block kernel 45
# arguments: #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_d88db3da71784e78873fbbfc17e12a5b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += v0[v20]
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

function kernel_d88db3da71784e78873fbbfc17e12a5b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_d88db3da71784e78873fbbfc17e12a5b_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 46
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_c9c120953a684cfdbd6e11beccb585b9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= 0
        for v20 = 1:v12
            v11[] += v0[v20]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v11,v8,v9,v10
    end
end)

function kernel_c9c120953a684cfdbd6e11beccb585b9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_c9c120953a684cfdbd6e11beccb585b9_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 47
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#9, #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_in_dense#16, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b0be9534c668486d95aece199e9a1d50_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v12,v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11
    end
end)

function kernel_b0be9534c668486d95aece199e9a1d50(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_b0be9534c668486d95aece199e9a1d50_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 48
# arguments: #remaining_in_dense#16 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#27 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, #remaining_in_alt#27, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5fe53915843f44c2aceb5c33ca90e7ee_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_5fe53915843f44c2aceb5c33ca90e7ee(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_5fe53915843f44c2aceb5c33ca90e7ee_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 49
# arguments: #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_nnz_count#17 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier_alt#28, #frontier_in_dense#30, #remaining_alt#14, G, decomp, degree, k, remaining, remaining_count, #remaining_nnz_count#17
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
    Finch.@finch_kernel function kernel_80c718a6b4374a24b9a3fce114b760c2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8 .= false
        v9 .= 0
        for v17 = 1:v10
            let v18 = v0[v17]
                v8[v17] <<Finch.initwrite(false)>>= v18
                v9[] += !isequal(v18,false)
            end
        end
        return v1,v2,v0,v3,v4,v5,v6,v8,v7,v9
    end
end)

function kernel_80c718a6b4374a24b9a3fce114b760c2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_80c718a6b4374a24b9a3fce114b760c2_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 50
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#28 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#14 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#8 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#8, #frontier_alt#28, #remaining_alt#14, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a51d0d98d846472c81ff3c2db21585a5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v8,v1,v2,v3,v4,v5,v6,v7,v0
    end
end)

function kernel_a51d0d98d846472c81ff3c2db21585a5(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_a51d0d98d846472c81ff3c2db21585a5_scalars(glam_s_v0, v1, v2, v3, v4, v5, glam_s_v6, v7, glam_s_v8)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v0 ? v0 : x, glam_results)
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
    local _init_arg_4, frontier, _init_arg_6, decomp, degree, remaining, remaining_count, k, _condition_8, _init_arg_15, _remaining_nnz_count_17, _remaining_alt_14, _init_arg_29, _frontier_alt_28, __frontier_alt_28_nnz_count_31, frontier_count, _condition_9, _remaining_in_dense_16, _frontier_in_dense_30, _remaining_count_0, _remaining_stored_19, _remaining_est_20, _remaining_use_dense_18, _remaining_nnz_delta_281, _remaining_stored_21, _remaining_to_sparse_22, __remaining_alt_14_stored_23, _remaining_est_24, _remaining_stored_25, _remaining_to_sparse_26, _frontier_stored_42, _remaining_nnz_delta_609, delta, _degree_1, _semiring_operand_12, _remaining_stored_33, _frontier_est_34, _frontier_use_dense_32, __frontier_alt_28_stored_35, _frontier_to_sparse_36, __remaining_alt_14_stored_38, _frontier_est_39, _frontier_use_dense_37, __frontier_alt_28_stored_40, _frontier_to_sparse_41, _remaining_in_alt_27
    glam_args = (G, )
    _init_arg_4 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_4, G, ) = kernel_6dd0c029c7b848cfbc46ae5b274ec364(G, _init_arg_4)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_4[]))), Int(_init_arg_4[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_4[])), Finch.PlusOneVector(Int64[])))
    _init_arg_4 = glam_release!(_init_arg_4, glam_args)
    _init_arg_6 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_6, G, frontier, ) = kernel_f2796ab0242b4f3aa64b7e2ec548100b(G, frontier, _init_arg_6)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_6[]))), Int(_init_arg_6[])))
    _init_arg_6 = glam_release!(_init_arg_6, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_8 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    _init_arg_15 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _remaining_nnz_count_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_condition_8, _init_arg_15, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_17, ) = kernel_516832e1b8b74ac68ba3e0029a04aeab(G, decomp, frontier, degree, remaining, remaining_count, k, _condition_8, _init_arg_15, _remaining_nnz_count_17, finch_size(G, 0), finch_size(G, 1))
    _remaining_alt_14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_15[]))), Int(_init_arg_15[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_15[])), Finch.PlusOneVector(Int64[])))
    _init_arg_15 = glam_release!(_init_arg_15, glam_args)
    _init_arg_29 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_condition_8, _init_arg_29, _remaining_alt_14, G, decomp, degree, k, remaining, remaining_count, ) = kernel_b308f330b7ad49a8900514c1522869d9(frontier, _condition_8, _remaining_alt_14, G, decomp, degree, k, remaining, remaining_count, _init_arg_29)
    frontier = glam_release!(frontier, glam_args)
    _frontier_alt_28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_29[]))), Int(_init_arg_29[])))
    _init_arg_29 = glam_release!(_init_arg_29, glam_args)
    __frontier_alt_28_nnz_count_31 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_alt_28_nnz_count_31 = glam_release!(__frontier_alt_28_nnz_count_31, glam_args)
    while _condition_8[]
        _condition_8 = glam_release!(_condition_8, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_9 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _remaining_in_dense_16 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _frontier_in_dense_30 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_condition_9, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_ed99fef7c9c84c578fc88f44f320d9a8(k, degree, remaining, decomp, _frontier_alt_28, _remaining_alt_14, G, remaining_count, frontier, frontier_count, _condition_9, _remaining_in_dense_16, _frontier_in_dense_30, finch_size(degree, 0), finch_size(remaining, 0))
        while _condition_9[]
            _condition_9 = glam_release!(_condition_9, glam_args)
            _remaining_count_0 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            glam_release!(remaining_count, glam_args)
            (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_22b1358c219d41d7bac13faf0b936101(remaining_count, frontier_count, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, _remaining_count_0)
            frontier_count = glam_release!(frontier_count, glam_args)
            if _frontier_in_dense_30[]
                if _remaining_in_dense_16[]
                    _remaining_in_dense_16 = glam_release!(_remaining_in_dense_16, glam_args)
                    _remaining_stored_19 = glam_nnz(remaining, _remaining_nnz_count_17, 0)
                    _remaining_est_20 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_18 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e1df95206c1142729e2b9dc1925a8249(_remaining_stored_19, _frontier_alt_28, remaining, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, frontier, k, remaining_count, _remaining_est_20, _remaining_use_dense_18)
                    _remaining_est_20 = glam_release!(_remaining_est_20, glam_args)
                    _remaining_stored_19 = glam_release!(_remaining_stored_19, glam_args)
                    if _remaining_use_dense_18[]
                        _remaining_nnz_delta_281 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_17, ) = kernel_c2a4bb41a7ae4d0da4f4a2bb89a65c1d(remaining, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_count_17, _remaining_nnz_delta_281, finch_size(remaining, 0))
                        _remaining_nnz_delta_281 = glam_release!(_remaining_nnz_delta_281, glam_args)
                        _remaining_use_dense_18 = glam_release!(_remaining_use_dense_18, glam_args)
                        _remaining_stored_21 = glam_nnz(remaining, _remaining_nnz_count_17, 0)
                        _remaining_use_dense_18 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_22 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_to_sparse_22, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9103236670134ea0aa29ffb8cfa38b11(_remaining_stored_21, remaining, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_18, _remaining_to_sparse_22)
                        _remaining_stored_21 = glam_release!(_remaining_stored_21, glam_args)
                        if _remaining_to_sparse_22[]
                            _remaining_to_sparse_22 = glam_release!(_remaining_to_sparse_22, glam_args)
                            _remaining_alt_14 = glam_release!(_remaining_alt_14, glam_args)
                            _remaining_alt_14 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0f31c2130cc844f69fdd0b3ac48be67b(remaining, _frontier_alt_28, _frontier_in_dense_30, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_14, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_22 = glam_release!(_remaining_to_sparse_22, glam_args)
                        end
                    else
                        _remaining_alt_14 = glam_release!(_remaining_alt_14, glam_args)
                        _remaining_alt_14 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_4df6f07b2ce648b7aa3216ec070ec7ef(remaining, _frontier_alt_28, _frontier_in_dense_30, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_14, finch_size(remaining, 0))
                    end
                else
                    _remaining_in_dense_16 = glam_release!(_remaining_in_dense_16, glam_args)
                    __remaining_alt_14_stored_23 = glam_dimension_size(_remaining_alt_14, 0)
                    _remaining_est_24 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_18 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e1df95206c1142729e2b9dc1925a8249(__remaining_alt_14_stored_23, _frontier_alt_28, remaining, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, frontier, k, remaining_count, _remaining_est_24, _remaining_use_dense_18)
                    __remaining_alt_14_stored_23 = glam_release!(__remaining_alt_14_stored_23, glam_args)
                    _remaining_est_24 = glam_release!(_remaining_est_24, glam_args)
                    if _remaining_use_dense_18[]
                        _remaining_nnz_count_17 = glam_release!(_remaining_nnz_count_17, glam_args)
                        remaining = glam_release!(remaining, glam_args)
                        remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_14, 0), ))
                        _remaining_nnz_count_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_17, ) = kernel_fbd753a51d2f4530ba58a61588ce5ab6(_remaining_alt_14, _frontier_alt_28, _frontier_in_dense_30, G, decomp, degree, frontier, k, remaining_count, remaining, _remaining_nnz_count_17, finch_size(_remaining_alt_14, 0))
                        _remaining_use_dense_18 = glam_release!(_remaining_use_dense_18, glam_args)
                        _remaining_stored_25 = glam_nnz(remaining, _remaining_nnz_count_17, 0)
                        _remaining_use_dense_18 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_26 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_to_sparse_26, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9103236670134ea0aa29ffb8cfa38b11(_remaining_stored_25, remaining, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_18, _remaining_to_sparse_26)
                        _remaining_stored_25 = glam_release!(_remaining_stored_25, glam_args)
                        if _remaining_to_sparse_26[]
                            _remaining_to_sparse_26 = glam_release!(_remaining_to_sparse_26, glam_args)
                            _remaining_alt_14 = glam_release!(_remaining_alt_14, glam_args)
                            _remaining_alt_14 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0f31c2130cc844f69fdd0b3ac48be67b(remaining, _frontier_alt_28, _frontier_in_dense_30, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_14, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_26 = glam_release!(_remaining_to_sparse_26, glam_args)
                        end
                    else
                        (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_eaac17b9d25c4dea9afedef81a54fd2b(_remaining_alt_14, _frontier_alt_28, _frontier_in_dense_30, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_remaining_alt_14, 0))
                    end
                end
            else
                _frontier_stored_42 = glam_dimension_size(frontier, 0)
                if _remaining_in_dense_16[]
                    _remaining_in_dense_16 = glam_release!(_remaining_in_dense_16, glam_args)
                    _remaining_stored_19 = glam_nnz(remaining, _remaining_nnz_count_17, 0)
                    _remaining_est_20 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_18 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8626662daaf14f919c05567ad9420136(_remaining_stored_19, frontier, _frontier_stored_42, remaining, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, k, remaining_count, _remaining_est_20, _remaining_use_dense_18)
                    _frontier_stored_42 = glam_release!(_frontier_stored_42, glam_args)
                    _remaining_est_20 = glam_release!(_remaining_est_20, glam_args)
                    _remaining_stored_19 = glam_release!(_remaining_stored_19, glam_args)
                    if _remaining_use_dense_18[]
                        _remaining_nnz_delta_609 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_17, ) = kernel_e56cf79b48d148eea168352c229c4231(remaining, frontier, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, k, remaining_count, _remaining_nnz_count_17, _remaining_nnz_delta_609, finch_size(remaining, 0))
                        _remaining_nnz_delta_609 = glam_release!(_remaining_nnz_delta_609, glam_args)
                        _remaining_use_dense_18 = glam_release!(_remaining_use_dense_18, glam_args)
                        _remaining_stored_21 = glam_nnz(remaining, _remaining_nnz_count_17, 0)
                        _remaining_use_dense_18 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_22 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_to_sparse_22, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9103236670134ea0aa29ffb8cfa38b11(_remaining_stored_21, remaining, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_18, _remaining_to_sparse_22)
                        _remaining_stored_21 = glam_release!(_remaining_stored_21, glam_args)
                        if _remaining_to_sparse_22[]
                            _remaining_to_sparse_22 = glam_release!(_remaining_to_sparse_22, glam_args)
                            _remaining_alt_14 = glam_release!(_remaining_alt_14, glam_args)
                            _remaining_alt_14 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0f31c2130cc844f69fdd0b3ac48be67b(remaining, _frontier_alt_28, _frontier_in_dense_30, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_14, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_22 = glam_release!(_remaining_to_sparse_22, glam_args)
                        end
                    else
                        _remaining_alt_14 = glam_release!(_remaining_alt_14, glam_args)
                        _remaining_alt_14 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6e33dfe8f8414163a192ef3235127bc5(remaining, frontier, _frontier_alt_28, _frontier_in_dense_30, _remaining_use_dense_18, G, decomp, degree, k, remaining_count, _remaining_alt_14, finch_size(remaining, 0))
                    end
                else
                    _remaining_in_dense_16 = glam_release!(_remaining_in_dense_16, glam_args)
                    __remaining_alt_14_stored_23 = glam_dimension_size(_remaining_alt_14, 0)
                    _remaining_est_24 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_18 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8626662daaf14f919c05567ad9420136(__remaining_alt_14_stored_23, frontier, _frontier_stored_42, remaining, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, k, remaining_count, _remaining_est_24, _remaining_use_dense_18)
                    __remaining_alt_14_stored_23 = glam_release!(__remaining_alt_14_stored_23, glam_args)
                    _frontier_stored_42 = glam_release!(_frontier_stored_42, glam_args)
                    _remaining_est_24 = glam_release!(_remaining_est_24, glam_args)
                    if _remaining_use_dense_18[]
                        _remaining_nnz_count_17 = glam_release!(_remaining_nnz_count_17, glam_args)
                        remaining = glam_release!(remaining, glam_args)
                        remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_14, 0), ))
                        _remaining_nnz_count_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_17, ) = kernel_b50b3ed0fec94f90a2e886831f996301(_remaining_alt_14, frontier, _frontier_alt_28, _frontier_in_dense_30, G, decomp, degree, k, remaining_count, remaining, _remaining_nnz_count_17, finch_size(_remaining_alt_14, 0))
                        _remaining_use_dense_18 = glam_release!(_remaining_use_dense_18, glam_args)
                        _remaining_stored_25 = glam_nnz(remaining, _remaining_nnz_count_17, 0)
                        _remaining_use_dense_18 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_26 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_to_sparse_26, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9103236670134ea0aa29ffb8cfa38b11(_remaining_stored_25, remaining, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_18, _remaining_to_sparse_26)
                        _remaining_stored_25 = glam_release!(_remaining_stored_25, glam_args)
                        if _remaining_to_sparse_26[]
                            _remaining_to_sparse_26 = glam_release!(_remaining_to_sparse_26, glam_args)
                            _remaining_alt_14 = glam_release!(_remaining_alt_14, glam_args)
                            _remaining_alt_14 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0f31c2130cc844f69fdd0b3ac48be67b(remaining, _frontier_alt_28, _frontier_in_dense_30, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_14, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_26 = glam_release!(_remaining_to_sparse_26, glam_args)
                        end
                    else
                        (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_4c5a967f73ec4dca814f0a01f6b47149(_remaining_alt_14, frontier, _frontier_alt_28, _frontier_in_dense_30, _remaining_use_dense_18, G, decomp, degree, k, remaining, remaining_count, finch_size(_remaining_alt_14, 0))
                    end
                end
            end
            _remaining_in_dense_16 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_in_dense_16, _remaining_use_dense_18, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9c00bbbdde0e40bba8569d3957425967(_remaining_use_dense_18, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_16)
            if _remaining_use_dense_18[]
                _remaining_use_dense_18 = glam_release!(_remaining_use_dense_18, glam_args)
                if _frontier_in_dense_30[]
                    _frontier_in_dense_30 = glam_release!(_frontier_in_dense_30, glam_args)
                    delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                    (_frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_955bf4d43dea4a1685beba853d4f4739(_frontier_alt_28, G, remaining, _remaining_alt_14, _remaining_in_dense_16, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_28, 0), finch_size(G, 1))
                else
                    _frontier_in_dense_30 = glam_release!(_frontier_in_dense_30, glam_args)
                    delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                    (_frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_8b998e697fea48128cc1f8c239ec2f50(frontier, G, remaining, _frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                end
                _degree_1 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                _semiring_operand_12 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(remaining, 0), ))
                glam_release!(degree, glam_args)
                (_frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, _semiring_operand_12, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_4dd800981bca4ebe83454873858aa4c8(remaining, degree, delta, k, _frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, G, decomp, frontier, remaining_count, _degree_1, _semiring_operand_12, finch_size(remaining, 0))
                delta = glam_release!(delta, glam_args)
                _remaining_stored_33 = glam_nnz(remaining, _remaining_nnz_count_17, 0)
                _frontier_est_34 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _frontier_use_dense_32 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_28, _frontier_use_dense_32, _remaining_alt_14, _remaining_in_dense_16, _semiring_operand_12, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d2aa28198e3446e49331e540ddab3687(_semiring_operand_12, _remaining_stored_33, _frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_est_34, _frontier_use_dense_32)
                _frontier_est_34 = glam_release!(_frontier_est_34, glam_args)
                _remaining_stored_33 = glam_release!(_remaining_stored_33, glam_args)
                if _frontier_use_dense_32[]
                    _frontier_alt_28 = glam_release!(_frontier_alt_28, glam_args)
                    _frontier_alt_28 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                    __frontier_alt_28_nnz_count_31 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, __frontier_alt_28_nnz_count_31, ) = kernel_3110c42e152642a0a3abf9b07f5d79a4(remaining, _semiring_operand_12, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining_count, _frontier_alt_28, __frontier_alt_28_nnz_count_31, finch_size(remaining, 0))
                    _frontier_use_dense_32 = glam_release!(_frontier_use_dense_32, glam_args)
                    _semiring_operand_12 = glam_release!(_semiring_operand_12, glam_args)
                    __frontier_alt_28_stored_35 = glam_nnz(_frontier_alt_28, __frontier_alt_28_nnz_count_31, 0)
                    __frontier_alt_28_nnz_count_31 = glam_release!(__frontier_alt_28_nnz_count_31, glam_args)
                    _frontier_use_dense_32 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _frontier_to_sparse_36 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_28, _frontier_to_sparse_36, _frontier_use_dense_32, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_26074adfa3674221a131d0c768d3f3df(__frontier_alt_28_stored_35, _frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_use_dense_32, _frontier_to_sparse_36)
                    __frontier_alt_28_stored_35 = glam_release!(__frontier_alt_28_stored_35, glam_args)
                    if _frontier_to_sparse_36[]
                        _frontier_to_sparse_36 = glam_release!(_frontier_to_sparse_36, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_28, 0), ))
                        (_frontier_alt_28, _frontier_use_dense_32, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0b7e90bfe3f24e259efe482ed757d1e5(_frontier_alt_28, _frontier_use_dense_32, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_28, 0))
                    else
                        _frontier_to_sparse_36 = glam_release!(_frontier_to_sparse_36, glam_args)
                    end
                else
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                    (_frontier_alt_28, _frontier_use_dense_32, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_73c555cd37784cb38d2b243e65304c60(remaining, _semiring_operand_12, _frontier_alt_28, _frontier_use_dense_32, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, k, remaining_count, frontier, finch_size(remaining, 0))
                    _semiring_operand_12 = glam_release!(_semiring_operand_12, glam_args)
                end
                _frontier_in_dense_30 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8e2c76677af347c791d63a603a9c1ed7(_frontier_use_dense_32, _frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_30)
                _frontier_use_dense_32 = glam_release!(_frontier_use_dense_32, glam_args)
            else
                _remaining_use_dense_18 = glam_release!(_remaining_use_dense_18, glam_args)
                if _frontier_in_dense_30[]
                    _frontier_in_dense_30 = glam_release!(_frontier_in_dense_30, glam_args)
                    delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                    (_frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_94dc0099b11c4c6fa6d6e5d93bf10d80(_frontier_alt_28, G, _remaining_alt_14, _remaining_in_dense_16, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_28, 0), finch_size(G, 1))
                else
                    _frontier_in_dense_30 = glam_release!(_frontier_in_dense_30, glam_args)
                    delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                    (_frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_a10f1941358a4088b8ed17a2687bdbfb(frontier, G, _remaining_alt_14, _frontier_alt_28, _remaining_in_dense_16, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                end
                _degree_1 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_14, 0), ))
                _semiring_operand_12 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_remaining_alt_14, 0), ))
                glam_release!(degree, glam_args)
                (_frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, _semiring_operand_12, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f928eeb6f7f340c58a3ae6d5f3ab8bb1(_remaining_alt_14, degree, delta, k, _frontier_alt_28, _remaining_in_dense_16, G, decomp, frontier, remaining, remaining_count, _degree_1, _semiring_operand_12, finch_size(_remaining_alt_14, 0))
                delta = glam_release!(delta, glam_args)
                __remaining_alt_14_stored_38 = glam_dimension_size(_remaining_alt_14, 0)
                _frontier_est_39 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _frontier_use_dense_37 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_28, _frontier_use_dense_37, _remaining_alt_14, _remaining_in_dense_16, _semiring_operand_12, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d2aa28198e3446e49331e540ddab3687(_semiring_operand_12, __remaining_alt_14_stored_38, _frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_est_39, _frontier_use_dense_37)
                __remaining_alt_14_stored_38 = glam_release!(__remaining_alt_14_stored_38, glam_args)
                _frontier_est_39 = glam_release!(_frontier_est_39, glam_args)
                if _frontier_use_dense_37[]
                    _frontier_alt_28 = glam_release!(_frontier_alt_28, glam_args)
                    _frontier_alt_28 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_14, 0), ))
                    __frontier_alt_28_nnz_count_31 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, __frontier_alt_28_nnz_count_31, ) = kernel_3105bc58253f47208d8777b916449a1d(_remaining_alt_14, _semiring_operand_12, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_alt_28, __frontier_alt_28_nnz_count_31, finch_size(_remaining_alt_14, 0))
                    _frontier_use_dense_37 = glam_release!(_frontier_use_dense_37, glam_args)
                    _semiring_operand_12 = glam_release!(_semiring_operand_12, glam_args)
                    __frontier_alt_28_stored_40 = glam_nnz(_frontier_alt_28, __frontier_alt_28_nnz_count_31, 0)
                    __frontier_alt_28_nnz_count_31 = glam_release!(__frontier_alt_28_nnz_count_31, glam_args)
                    _frontier_use_dense_37 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _frontier_to_sparse_41 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (_frontier_alt_28, _frontier_to_sparse_41, _frontier_use_dense_37, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_26074adfa3674221a131d0c768d3f3df(__frontier_alt_28_stored_40, _frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_use_dense_37, _frontier_to_sparse_41)
                    __frontier_alt_28_stored_40 = glam_release!(__frontier_alt_28_stored_40, glam_args)
                    if _frontier_to_sparse_41[]
                        _frontier_to_sparse_41 = glam_release!(_frontier_to_sparse_41, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_28, 0), ))
                        (_frontier_alt_28, _frontier_use_dense_37, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0b7e90bfe3f24e259efe482ed757d1e5(_frontier_alt_28, _frontier_use_dense_37, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_28, 0))
                    else
                        _frontier_to_sparse_41 = glam_release!(_frontier_to_sparse_41, glam_args)
                    end
                else
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_14, 0), ))
                    (_frontier_alt_28, _frontier_use_dense_37, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_170e099f84214ba48e278c894532dee9(_remaining_alt_14, _semiring_operand_12, _frontier_alt_28, _frontier_use_dense_37, _remaining_in_dense_16, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_remaining_alt_14, 0))
                    _semiring_operand_12 = glam_release!(_semiring_operand_12, glam_args)
                end
                _frontier_in_dense_30 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8e2c76677af347c791d63a603a9c1ed7(_frontier_use_dense_37, _frontier_alt_28, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_30)
                _frontier_use_dense_37 = glam_release!(_frontier_use_dense_37, glam_args)
            end
            if _frontier_in_dense_30[]
                frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_d88db3da71784e78873fbbfc17e12a5b(_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_28, 0))
            else
                frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_c9c120953a684cfdbd6e11beccb585b9(frontier, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
            end
            _condition_9 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (_condition_9, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_b0be9534c668486d95aece199e9a1d50(frontier_count, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_in_dense_16, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_9)
        end
        _condition_9 = glam_release!(_condition_9, glam_args)
        _remaining_in_alt_27 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, _remaining_in_alt_27, G, decomp, degree, k, remaining, remaining_count, ) = kernel_5fe53915843f44c2aceb5c33ca90e7ee(_remaining_in_dense_16, _frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_27)
        _remaining_in_dense_16 = glam_release!(_remaining_in_dense_16, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_27[]
            _remaining_in_alt_27 = glam_release!(_remaining_in_alt_27, glam_args)
            _remaining_nnz_count_17 = glam_release!(_remaining_nnz_count_17, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_14, 0), ))
            _remaining_nnz_count_17 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_frontier_alt_28, _frontier_in_dense_30, _remaining_alt_14, G, decomp, degree, k, remaining, remaining_count, _remaining_nnz_count_17, ) = kernel_80c718a6b4374a24b9a3fce114b760c2(_remaining_alt_14, _frontier_alt_28, _frontier_in_dense_30, G, decomp, degree, k, remaining_count, remaining, _remaining_nnz_count_17, finch_size(_remaining_alt_14, 0))
        else
            _remaining_in_alt_27 = glam_release!(_remaining_in_alt_27, glam_args)
        end
        if _frontier_in_dense_30[]
            _frontier_in_dense_30 = glam_release!(_frontier_in_dense_30, glam_args)
        else
            _frontier_in_dense_30 = glam_release!(_frontier_in_dense_30, glam_args)
        end
        _condition_8 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_condition_8, _frontier_alt_28, _remaining_alt_14, G, decomp, degree, k, remaining, remaining_count, ) = kernel_a51d0d98d846472c81ff3c2db21585a5(remaining_count, _frontier_alt_28, _remaining_alt_14, G, decomp, degree, k, remaining, _condition_8)
    end
    _condition_8 = glam_release!(_condition_8, glam_args)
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
