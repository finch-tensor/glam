module Glam_kcore_all

using Finch

first_arg(x, y...) = x
# Python modes count from the last Julia axis, starting at 0.
finch_size(t, mode) = size(t)[length(size(t)) - mode]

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

function glam_child_positions(
    lvl::Union{Finch.SparseListLevel, Finch.SparseByteMapLevel, Finch.SparseHashLevel},
)
    ptr = lvl.ptr
    return (ptr[end] - ptr[1]) / (length(ptr) - 1)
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

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#26405 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#26405, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_6ea10174e2fc477ca468430455fed3b4(v0,v1)
        v1[] := finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26407 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#26407, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_b381e75fb9d44be49bf214754464d7f5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
        v2 .= 0
        for v12 = 1:v7
            for v13 = 1:v8
                v2[v12] += v0[v13,v12]
            end
        end
        v3 .= false
        for v14 = 1:v10
            v3[v14] <<Finch.initwrite(false)>>= (v2[v14] > 0)
        end
        v4 .= 0
        for v15 = 1:v11
            v4[] += v3[v15]
        end
        v5[] := 0
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v4[] > 0)
        return v6,v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 2
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26408 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#26410 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #condition#26408, #init_arg#26410, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = 1
        v18 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_816016fd9ff74e018e1852f3c553385c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
        v0[] += 1
        v13 .= false
        for v25 = 1:v17
            if !isequal(isequal(v1[v25],v0[]),false)
                v13[v25] <<Finch.initwrite(false)>>= isequal(v1[v25],v0[])
            end
        end
        v14 .= 0
        for v26 = 1:v24
            v14[] += v13[v26]
        end
        for v27 = 1:v18
            if v2[v27]
                v3[v27] := v0[]
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        v16[] := finch_size(v2,0)
        return v4,v5,v6,v7,v8,v9,v10,v15,v16,v11,v3,v1,v13,v14,v0,v2,v12
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#26408 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#26418 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #condition#26408, #init_arg#26418, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_78389168cdfb436c9cb674d77f7ae125(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := true
        v18[] := finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v17,v10,v11,v12,v0,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#26408 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #condition#26408, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4b65097304fb47ad9f4986a7eb5c2eca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19[] := false
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 5
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_count#26399 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = 1
    Finch.@finch_kernel function kernel_1d8533b342454340aa15ca1c6b72ad28(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v19[] := (v0[] - v1[])
        for v30 = 1:v21
            v2[v30] &= !(v3[v30])
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v2,v19
    end
end)

# block kernel 6
# arguments: #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#26429 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#26432 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#26433 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#26434 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #push_pull_condition#26434, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_33f41eec503d4bffb5581721709db53d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v20[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v21[] := (v19[] <= v20[])
        return v3,v6,v7,v8,v9,v0,v5,v10,v11,v21,v12,v13,v4,v14,v15,v16,v17,v1,v18
    end
end)

# block kernel 7
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, delta, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_08dc1be54e814425b860721d26bccb4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[Finch.follow(v31)],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14,v15,v18,v16,v2,v17
    end
end)

# block kernel 8
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, delta, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_5048533b17cb425bbf893e7d144950a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[v31])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1,v14,v15,v18,v16,v2,v17
    end
end)

# block kernel 9
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#26400 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26408 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #condition#26408, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v33 = 1
    Finch.@finch_kernel function kernel_84401d26a64c47b98af64ce5a075e3da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v33)
        v18 .= 0
        for v34 = 1:v22
            v18[v34] <<Finch.initwrite(0)>>= ifelse(v0[v34],(v1[v34] - v2[v34]),0)
        end
        v19 .= false
        for v35 = 1:v22
            if !isequal(Finch.and(v0[v35],(v18[v35] <= v3[])),false)
                v19[v35] <<Finch.initwrite(false)>>= Finch.and(v0[v35],(v18[v35] <= v3[]))
            end
        end
        v20 .= 0
        for v36 = 1:v33
            v20[] += v19[v36]
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v21,v11,v12,v13,v14,v15,v16,v18,v19,v20,v3,v0,v17
    end
end)

# block kernel 10
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#26399 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_34425d0d6cb44e09b85c7a56e15c588a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 11
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#26414 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#26412 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#26413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_to_sparse#26413, #remaining_use_dense#26412, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_42eacc41740c4e7d983c0cbe38ceb2d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            v0[v30] &= !(v1[v30])
        end
        v17 .= 0
        for v31 = 1:v20
            v17[] += !isequal(v0[v31],false)
        end
        v18[] := (v17[] > (0.1 * finch_size(v0,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v19,v18,v11,v12,v13,v14,v15,v0,v16
    end
end)

# block kernel 12
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#26412 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_use_dense#26412, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_6230905ce9d84be9b16df9d77e6a324d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            if !isequal(v0[v28],false)
                v17[v28] <<Finch.initwrite(false)>>= v0[v28]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v17,v10,v11,v12,v13,v14,v15,v0,v16
    end
end)

# block kernel 13
# arguments: #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = 1
    Finch.@finch_kernel function kernel_3e6bd7b84279412f83231f8345bf5e6a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 14
# arguments: #remaining_stored#26415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#26412 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_use_dense#26412, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1bf818be835149cf90a40c6a438abdf8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v18,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 15
# arguments: #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#26412 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_use_dense#26412, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = 1
    Finch.@finch_kernel function kernel_15c48b788f894e559d7820b827769874(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v17,v16
    end
end)

# block kernel 16
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#26414 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#26412 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#26413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_to_sparse#26413, #remaining_use_dense#26412, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_b6c007132eb7419dae2e80421bd84c9e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            v0[v30] &= !(v1[v30])
        end
        v17 .= 0
        for v31 = 1:v20
            v17[] += !isequal(v0[v31],false)
        end
        v18[] := (v17[] > (0.1 * finch_size(v0,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v19,v18,v12,v13,v14,v1,v15,v0,v16
    end
end)

# block kernel 17
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#26412 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_use_dense#26412, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_6230905ce9d84be9b16df9d77e6a324d

# block kernel 18
# arguments: #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = 1
    Finch.@finch_kernel function kernel_8a6427b51e2f49ef8e6de761ae494c0e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v1,v14,v15,v16
    end
end)

# block kernel 19
# arguments: #remaining_stored#26415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#26412 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_use_dense#26412, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_1bf818be835149cf90a40c6a438abdf8

# block kernel 20
# arguments: #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#26412 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_use_dense#26412, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_15c48b788f894e559d7820b827769874

# block kernel 21
# arguments: #remaining_use_dense#26412 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, #remaining_use_dense#26412, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ff17cbd62c894640b2e14f33caa28070(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v18,v0,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 22
# arguments: #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#26438 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#26439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#26440 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #push_pull_condition#26440, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a1d4054766474f6f9776a2c32425ba87(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v19[] := (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v20[] := (v18[] <= v19[])
        return v6,v3,v7,v8,v9,v0,v5,v2,v10,v20,v11,v12,v4,v13,v14,v15,v16,v1,v17
    end
end)

# block kernel 23
# arguments: #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_c0014156e9394c01b3dd4b41afa022db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[v31],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v0,v9,v10,v11,v12,v13,v14,v18,v15,v16,v2,v17
    end
end)

# block kernel 24
# arguments: #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_cfb3ef372b9d4593940f38568fa99928(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[v31])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v1,v13,v14,v18,v15,v16,v2,v17
    end
end)

# block kernel 25
# arguments: #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#26442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#26445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#26446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#26447 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #push_pull_condition#26447, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e213a06fd49b4ba2bb9194801c9a1270(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19[] := (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v20[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v21[] := (v19[] <= v20[])
        return v6,v7,v3,v8,v9,v0,v5,v10,v11,v21,v12,v13,v4,v14,v15,v16,v17,v1,v18
    end
end)

# block kernel 26
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_b96ae641487f4c298171cac10c3b4568(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[Finch.follow(v31)],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14,v15,v18,v0,v16,v2,v17
    end
end)

# block kernel 27
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_55751cc3b6424f3ca1aa1e3469fe322a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[v31])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1,v14,v15,v18,v0,v16,v2,v17
    end
end)

# block kernel 28
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#26400 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #degree#26400, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_f0abb3972f5f42dbb9295136fe2b50ee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
        v19 .= 0
        for v32 = 1:v20
            v19[v32] <<Finch.initwrite(0)>>= ifelse(v0[v32],(v1[v32] - v2[v32]),0)
        end
        v1 .= 0
        for v33 = 1:v31
            v1[v33] <<Finch.initwrite(0)>>= v19[v33]
        end
        return v3,v4,v5,v6,v7,v8,v9,v19,v10,v11,v12,v13,v14,v15,v1,v16,v17,v0,v18
    end
end)

# block kernel 29
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#26400 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#26422 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#26420 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#26421 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_to_sparse#26421, #frontier_use_dense#26420, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_a5f43da5006a455a80914e08d42fe0e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
        v17 .= false
        for v32 = 1:v21
            v17[v32] <<Finch.initwrite(false)>>= Finch.and(v0[v32],(v1[v32] <= v2[]))
        end
        v18 .= 0
        for v33 = 1:v31
            v18[] += !isequal(v17[v33],false)
        end
        v19[] := (v18[] > (0.1 * finch_size(v17,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v3,v4,v5,v6,v7,v8,v9,v17,v20,v19,v10,v11,v12,v13,v14,v15,v2,v0,v16
    end
end)

# block kernel 30
# arguments: #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#26420 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_use_dense#26420, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_a8db81baeec44c9b82082a24ca728ace(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            if !isequal(v0[v28],false)
                v17[v28] <<Finch.initwrite(false)>>= v0[v28]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v17,v14,v15,v16
    end
end)

# block kernel 31
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#26400 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_60caf8ecae9a463da95695de260b921a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v29 = 1:v18
            if !isequal(Finch.and(v0[v29],(v1[v29] <= v2[])),false)
                v17[v29] <<Finch.initwrite(false)>>= Finch.and(v0[v29],(v1[v29] <= v2[]))
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v2,v0,v16
    end
end)

# block kernel 32
# arguments: #frontier_stored#26423 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#26420 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_use_dense#26420, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5c9714940e514b40b0795d502a9f20a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v18,v10,v11,v12,v13,v14,v1,v15,v16,v17
    end
end)

# block kernel 33
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#26420 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_use_dense#26420, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = 1
    Finch.@finch_kernel function kernel_83bd8cd5c69e4026beecdb6a15a3f231(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16
    end
end)

# block kernel 34
# arguments: #frontier_use_dense#26420 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9a49f27098584706b92310ae142f91d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 35
# arguments: #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#26409_stored#26449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#26452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#26453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#26454 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #push_pull_condition#26454, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_dd4144bd5895474299798dcf3614fb21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19[] := (max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v2,0),v3[]),1))
        v20[] := (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v21[] := (v19[] <= v20[])
        return v6,v7,v8,v3,v9,v0,v5,v2,v10,v21,v11,v12,v4,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 36
# arguments: #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_f1f894ca7362404b93ca799034723299(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[v31],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v0,v9,v2,v10,v11,v12,v13,v18,v14,v15,v16,v17
    end
end)

# block kernel 37
# arguments: #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_1059bbe5213f420da8656537a111cf53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[Finch.follow(v31)])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v2,v11,v1,v12,v13,v18,v14,v15,v16,v17
    end
end)

# block kernel 38
# arguments: #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#26409_stored#26456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#26457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#26460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#26461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#26462 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #push_pull_condition#26462, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_87d9462b6f3b4e37b2bb0f4362126359(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20[] := (max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],v3[]),1))
        v21[] := (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v22[] := (v20[] <= v21[])
        return v6,v7,v8,v9,v3,v0,v5,v10,v11,v22,v12,v13,v4,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 39
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_99c566d4ec1847d68ed9148c1960c3d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0
        for v30 = 1:v20
            if !isequal(v2[v30],false)
                for v31 = 1:v19
                    v18[v30] += Finch.and(Finch.and(v0[Finch.follow(v31)],v1[v31,v30]),v2[v30])
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v2,v11,v12,v13,v14,v18,v0,v15,v16,v17
    end
end)

# block kernel 40
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_0f47c9713284402490bf4cdac692355a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= 0
        for v30 = 1:v19
            if !isequal(v0[v30],false)
                for v31 = 1:v21
                    v18[v31] += Finch.and(Finch.and(v0[v30],v1[v31,v30]),v2[Finch.follow(v31)])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v2,v12,v1,v13,v14,v18,v0,v15,v16,v17
    end
end)

# block kernel 41
# arguments: #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#26400 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #degree#26400, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v20 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_1f8c5126b95d48e099c985306da9be95(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
        v19 .= 0
        for v32 = 1:v20
            v19[v32] <<Finch.initwrite(0)>>= ifelse(v0[v32],(v1[v32] - v2[v32]),0)
        end
        v1 .= 0
        for v33 = 1:v31
            v1[v33] <<Finch.initwrite(0)>>= v19[v33]
        end
        return v3,v4,v5,v6,v7,v8,v9,v19,v10,v11,v0,v12,v13,v14,v1,v15,v16,v17,v18
    end
end)

# block kernel 42
# arguments: #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#26400 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#26426 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#26424 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#26425 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_to_sparse#26425, #frontier_use_dense#26424, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_708fa680686047aaa2ded43363f43b22(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
        v17 .= false
        for v32 = 1:v21
            v17[v32] <<Finch.initwrite(false)>>= Finch.and(v0[v32],(v1[v32] <= v2[]))
        end
        v18 .= 0
        for v33 = 1:v31
            v18[] += !isequal(v17[v33],false)
        end
        v19[] := (v18[] > (0.1 * finch_size(v17,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v3,v4,v5,v6,v7,v8,v9,v17,v20,v19,v0,v10,v11,v12,v13,v14,v2,v15,v16
    end
end)

# block kernel 43
# arguments: #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#26424 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_use_dense#26424, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_a8db81baeec44c9b82082a24ca728ace

# block kernel 44
# arguments: #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#26400 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_86b223c9490d4929bf4ba7c3e0a51eea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v29 = 1:v18
            if !isequal(Finch.and(v0[v29],(v1[v29] <= v2[])),false)
                v17[v29] <<Finch.initwrite(false)>>= Finch.and(v0[v29],(v1[v29] <= v2[]))
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v17,v2,v15,v16
    end
end)

# block kernel 45
# arguments: #frontier_stored#26427 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#26424 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_use_dense#26424, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_5c9714940e514b40b0795d502a9f20a1

# block kernel 46
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#26424 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_use_dense#26424, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_83bd8cd5c69e4026beecdb6a15a3f231

# block kernel 47
# arguments: #frontier_use_dense#26424 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_9a49f27098584706b92310ae142f91d6

# block kernel 48
# arguments: #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = 1
    Finch.@finch_kernel function kernel_0733d94a194f495298ee9fff1b76cb6a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v18,v15,v16,v17
    end
end)

# block kernel 49
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = 1
    Finch.@finch_kernel function kernel_77b5c5697efa461a8a160faac6227579(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v18,v15,v16,v17
    end
end)

# block kernel 50
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26408 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #condition#26408, #frontier_alt#26417, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_dense#26411, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1e33e7b48b4e4b64b379faee9dad57b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v4,v5,v6,v7,v19,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18
    end
end)

# block kernel 51
# arguments: #remaining_in_dense#26411 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#26416 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_in_dense#26419, #remaining_alt#26409, #remaining_in_alt#26416, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9d9bdcd191e64aa083918b3ea8386c81(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 52
# arguments: #remaining_alt#26409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#26419 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #frontier_in_dense#26419, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_082e562dc7f34d3b928fa1ee06957b48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v23 = 1:v15
            v14[v23] <<Finch.initwrite(false)>>= v0[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v13
    end
end)

# block kernel 53
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26428_stored#26430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26435_stored#26436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26441_stored#26443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26448_stored#26450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26455_stored#26458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26428 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#26407 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26428_stored#26430, ##G_T#26435_stored#26436, ##G_T#26441_stored#26443, ##G_T#26448_stored#26450, ##G_T#26455_stored#26458, #G_T#26428, #G_stored#26431, #condition#26407, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3e99dc38af52492592bc52c88cfcced2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v4,v5,v6,v7,v13,v8,v9,v10,v11,v12,v0
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Vector{Int64}(undef, d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))

function kcore_all(G)
    local _init_arg_26405, decomp, degree, remaining, remaining_count, k, _condition_26407, _G_T_26428, _G_stored_26431, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, frontier, frontier_count, _condition_26408, _init_arg_26410, _remaining_alt_26409, _remaining_in_dense_26411, _init_arg_26418, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_count_26399, _frontier_stored_26429, _push_pull_cost_26432, _push_pull_cost_26433, _push_pull_condition_26434, delta, _degree_26400, _remaining_nnz_26414, _remaining_use_dense_26412, _remaining_to_sparse_26413, _remaining_stored_26415, _push_pull_cost_26438, _push_pull_cost_26439, _push_pull_condition_26440, _frontier_stored_26442, _push_pull_cost_26445, _push_pull_cost_26446, _push_pull_condition_26447, _frontier_nnz_26422, _frontier_use_dense_26420, _frontier_to_sparse_26421, _frontier_stored_26423, __remaining_alt_26409_stored_26449, _push_pull_cost_26452, _push_pull_cost_26453, _push_pull_condition_26454, __remaining_alt_26409_stored_26456, _frontier_stored_26457, _push_pull_cost_26460, _push_pull_cost_26461, _push_pull_condition_26462, _frontier_nnz_26426, _frontier_use_dense_26424, _frontier_to_sparse_26425, _frontier_stored_26427, _remaining_in_alt_26416
    glam_args = (G, )
    _init_arg_26405 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_26405, G, ) = kernel_6ea10174e2fc477ca468430455fed3b4(G, _init_arg_26405)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_26405[]))), Int(_init_arg_26405[])))
    _init_arg_26405 = glam_release!(_init_arg_26405, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_26407 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_26407, G, decomp, degree, k, remaining, remaining_count, ) = kernel_b381e75fb9d44be49bf214754464d7f5(G, decomp, degree, remaining, remaining_count, k, _condition_26407, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0))
    _G_T_26428 = glam_transpose(G, (1, 0,))
    _G_stored_26431 = glam_dimension_size(G, 1)
    __G_T_26428_stored_26430 = glam_dimension_size(_G_T_26428, 1)
    __G_T_26435_stored_26436 = glam_dimension_size(_G_T_26428, 1)
    __G_T_26441_stored_26443 = glam_dimension_size(_G_T_26428, 1)
    __G_T_26448_stored_26450 = glam_dimension_size(_G_T_26428, 1)
    __G_T_26455_stored_26458 = glam_dimension_size(_G_T_26428, 1)
    while _condition_26407[]
        _condition_26407 = glam_release!(_condition_26407, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_26408 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_26410 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _condition_26408, _init_arg_26410, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_816016fd9ff74e018e1852f3c553385c(k, degree, remaining, decomp, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, G, remaining_count, frontier, frontier_count, _condition_26408, _init_arg_26410, finch_size(degree, 0), finch_size(remaining, 0), finch_size(frontier, 0))
        _remaining_alt_26409 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_26410[]))), Int(_init_arg_26410[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_26410[])), Finch.PlusOneVector(Int64[])))
        _init_arg_26410 = glam_release!(_init_arg_26410, glam_args)
        _remaining_in_dense_26411 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_26418 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _condition_26408, _init_arg_26418, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_78389168cdfb436c9cb674d77f7ae125(frontier, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _condition_26408, _remaining_alt_26409, G, decomp, degree, frontier_count, k, remaining, remaining_count, _remaining_in_dense_26411, _init_arg_26418)
        _frontier_alt_26417 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_26418[]))), Int(_init_arg_26418[])))
        _init_arg_26418 = glam_release!(_init_arg_26418, glam_args)
        _frontier_in_dense_26419 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _condition_26408, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_4b65097304fb47ad9f4986a7eb5c2eca(__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _condition_26408, _frontier_alt_26417, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, _frontier_in_dense_26419)
        while _condition_26408[]
            _condition_26408 = glam_release!(_condition_26408, glam_args)
            _remaining_count_26399 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            glam_release!(remaining_count, glam_args)
            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1d8533b342454340aa15ca1c6b72ad28(remaining_count, frontier_count, remaining, frontier, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, k, _remaining_count_26399, finch_size(frontier, 0))
            frontier_count = glam_release!(frontier_count, glam_args)
            _frontier_stored_26429 = glam_dimension_size(frontier, 0)
            _push_pull_cost_26432 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _push_pull_cost_26433 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _push_pull_condition_26434 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _push_pull_condition_26434, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_33f41eec503d4bffb5581721709db53d(_G_T_26428, remaining, _frontier_stored_26429, __G_T_26428_stored_26430, G, _G_stored_26431, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, decomp, degree, frontier, k, remaining_count, _push_pull_cost_26432, _push_pull_cost_26433, _push_pull_condition_26434)
            _frontier_stored_26429 = glam_release!(_frontier_stored_26429, glam_args)
            _push_pull_cost_26432 = glam_release!(_push_pull_cost_26432, glam_args)
            _push_pull_cost_26433 = glam_release!(_push_pull_cost_26433, glam_args)
            if _push_pull_condition_26434[]
                _push_pull_condition_26434 = glam_release!(_push_pull_condition_26434, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_26428, 0), ))
                (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_08dc1be54e814425b860721d26bccb4d(frontier, _G_T_26428, remaining, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_26428, 0))
                frontier = glam_release!(frontier, glam_args)
            else
                _push_pull_condition_26434 = glam_release!(_push_pull_condition_26434, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_5048533b17cb425bbf893e7d144950a6(frontier, G, remaining, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                frontier = glam_release!(frontier, glam_args)
            end
            _degree_26400 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
            frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_26408 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(degree, glam_args)
            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _condition_26408, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_84401d26a64c47b98af64ce5a075e3da(remaining, degree, delta, k, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, remaining_count, _degree_26400, frontier, frontier_count, _condition_26408, finch_size(remaining, 0), finch_size(frontier, 0))
            delta = glam_release!(delta, glam_args)
            while _condition_26408[]
                _condition_26408 = glam_release!(_condition_26408, glam_args)
                _remaining_count_26399 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                glam_release!(remaining_count, glam_args)
                (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_34425d0d6cb44e09b85c7a56e15c588a(remaining_count, frontier_count, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, _remaining_count_26399)
                frontier_count = glam_release!(frontier_count, glam_args)
                if _frontier_in_dense_26419[]
                    if _remaining_in_dense_26411[]
                        _remaining_in_dense_26411 = glam_release!(_remaining_in_dense_26411, glam_args)
                        _remaining_nnz_26414 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_26412 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_26413 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_to_sparse_26413, _remaining_use_dense_26412, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_42eacc41740c4e7d983c0cbe38ceb2d5(remaining, _frontier_alt_26417, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_in_dense_26419, _remaining_alt_26409, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_26414, _remaining_use_dense_26412, _remaining_to_sparse_26413, finch_size(remaining, 0), finch_size(_frontier_alt_26417, 0))
                        _remaining_nnz_26414 = glam_release!(_remaining_nnz_26414, glam_args)
                        if _remaining_to_sparse_26413[]
                            _remaining_to_sparse_26413 = glam_release!(_remaining_to_sparse_26413, glam_args)
                            _remaining_alt_26409 = glam_release!(_remaining_alt_26409, glam_args)
                            _remaining_alt_26409 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_use_dense_26412, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6230905ce9d84be9b16df9d77e6a324d(remaining, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_use_dense_26412, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_26409, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_26413 = glam_release!(_remaining_to_sparse_26413, glam_args)
                        end
                    else
                        _remaining_in_dense_26411 = glam_release!(_remaining_in_dense_26411, glam_args)
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_3e6bd7b84279412f83231f8345bf5e6a(_remaining_alt_26409, _frontier_alt_26417, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_in_dense_26419, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_frontier_alt_26417, 0))
                        _remaining_stored_26415 = glam_dimension_size(_remaining_alt_26409, 0)
                        _remaining_use_dense_26412 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_use_dense_26412, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1bf818be835149cf90a40c6a438abdf8(_remaining_stored_26415, _remaining_alt_26409, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_26412)
                        _remaining_stored_26415 = glam_release!(_remaining_stored_26415, glam_args)
                        if _remaining_use_dense_26412[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_26409, 0), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_use_dense_26412, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_15c48b788f894e559d7820b827769874(_remaining_alt_26409, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_use_dense_26412, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_26409, 0))
                        end
                    end
                else
                    if _remaining_in_dense_26411[]
                        _remaining_in_dense_26411 = glam_release!(_remaining_in_dense_26411, glam_args)
                        _remaining_nnz_26414 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_26412 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_26413 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_to_sparse_26413, _remaining_use_dense_26412, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_b6c007132eb7419dae2e80421bd84c9e(remaining, frontier, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, G, decomp, degree, k, remaining_count, _remaining_nnz_26414, _remaining_use_dense_26412, _remaining_to_sparse_26413, finch_size(remaining, 0), finch_size(frontier, 0))
                        _remaining_nnz_26414 = glam_release!(_remaining_nnz_26414, glam_args)
                        if _remaining_to_sparse_26413[]
                            _remaining_to_sparse_26413 = glam_release!(_remaining_to_sparse_26413, glam_args)
                            _remaining_alt_26409 = glam_release!(_remaining_alt_26409, glam_args)
                            _remaining_alt_26409 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_use_dense_26412, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6230905ce9d84be9b16df9d77e6a324d(remaining, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_use_dense_26412, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_26409, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_26413 = glam_release!(_remaining_to_sparse_26413, glam_args)
                        end
                    else
                        _remaining_in_dense_26411 = glam_release!(_remaining_in_dense_26411, glam_args)
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8a6427b51e2f49ef8e6de761ae494c0e(_remaining_alt_26409, frontier, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, G, decomp, degree, k, remaining, remaining_count, finch_size(frontier, 0))
                        _remaining_stored_26415 = glam_dimension_size(_remaining_alt_26409, 0)
                        _remaining_use_dense_26412 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_use_dense_26412, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1bf818be835149cf90a40c6a438abdf8(_remaining_stored_26415, _remaining_alt_26409, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_26412)
                        _remaining_stored_26415 = glam_release!(_remaining_stored_26415, glam_args)
                        if _remaining_use_dense_26412[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_26409, 0), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_use_dense_26412, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_15c48b788f894e559d7820b827769874(_remaining_alt_26409, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_use_dense_26412, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_26409, 0))
                        end
                    end
                end
                _remaining_in_dense_26411 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, _remaining_use_dense_26412, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_ff17cbd62c894640b2e14f33caa28070(_remaining_use_dense_26412, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_26411)
                if _remaining_use_dense_26412[]
                    _remaining_use_dense_26412 = glam_release!(_remaining_use_dense_26412, glam_args)
                    if _frontier_in_dense_26419[]
                        _push_pull_cost_26438 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_26439 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_26440 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _push_pull_condition_26440, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a1d4054766474f6f9776a2c32425ba87(_G_T_26428, remaining, _frontier_alt_26417, __G_T_26435_stored_26436, G, _G_stored_26431, __G_T_26428_stored_26430, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, decomp, degree, frontier, k, remaining_count, _push_pull_cost_26438, _push_pull_cost_26439, _push_pull_condition_26440)
                        _push_pull_cost_26438 = glam_release!(_push_pull_cost_26438, glam_args)
                        _push_pull_cost_26439 = glam_release!(_push_pull_cost_26439, glam_args)
                        if _push_pull_condition_26440[]
                            _push_pull_condition_26440 = glam_release!(_push_pull_condition_26440, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_26428, 0), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_c0014156e9394c01b3dd4b41afa022db(_frontier_alt_26417, _G_T_26428, remaining, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_stored_26431, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_26417, 0), finch_size(_G_T_26428, 0))
                        else
                            _push_pull_condition_26440 = glam_release!(_push_pull_condition_26440, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_cfb3ef372b9d4593940f38568fa99928(_frontier_alt_26417, G, remaining, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_26417, 0), finch_size(G, 1))
                        end
                    else
                        _frontier_stored_26442 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_26445 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_26446 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_26447 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _push_pull_condition_26447, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e213a06fd49b4ba2bb9194801c9a1270(_G_T_26428, remaining, _frontier_stored_26442, __G_T_26441_stored_26443, G, _G_stored_26431, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, decomp, degree, frontier, k, remaining_count, _push_pull_cost_26445, _push_pull_cost_26446, _push_pull_condition_26447)
                        _frontier_stored_26442 = glam_release!(_frontier_stored_26442, glam_args)
                        _push_pull_cost_26445 = glam_release!(_push_pull_cost_26445, glam_args)
                        _push_pull_cost_26446 = glam_release!(_push_pull_cost_26446, glam_args)
                        if _push_pull_condition_26447[]
                            _push_pull_condition_26447 = glam_release!(_push_pull_condition_26447, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_26428, 0), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_b96ae641487f4c298171cac10c3b4568(frontier, _G_T_26428, remaining, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_26428, 0))
                        else
                            _push_pull_condition_26447 = glam_release!(_push_pull_condition_26447, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_55751cc3b6424f3ca1aa1e3469fe322a(frontier, G, remaining, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_26400 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                    (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _degree_26400, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f0abb3972f5f42dbb9295136fe2b50ee(remaining, degree, delta, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, frontier, k, remaining_count, _degree_26400, finch_size(remaining, 0), finch_size(_degree_26400, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_26419[]
                        _frontier_in_dense_26419 = glam_release!(_frontier_in_dense_26419, glam_args)
                        _frontier_alt_26417 = glam_release!(_frontier_alt_26417, glam_args)
                        _frontier_alt_26417 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                        _frontier_nnz_26422 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_26420 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_26421 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_to_sparse_26421, _frontier_use_dense_26420, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a5f43da5006a455a80914e08d42fe0e3(remaining, _degree_26400, k, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, remaining_count, _frontier_alt_26417, _frontier_nnz_26422, _frontier_use_dense_26420, _frontier_to_sparse_26421, finch_size(remaining, 0), finch_size(_frontier_alt_26417, 0))
                        _degree_26400 = glam_release!(_degree_26400, glam_args)
                        _frontier_nnz_26422 = glam_release!(_frontier_nnz_26422, glam_args)
                        if _frontier_to_sparse_26421[]
                            _frontier_to_sparse_26421 = glam_release!(_frontier_to_sparse_26421, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_26417, 0), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_use_dense_26420, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a8db81baeec44c9b82082a24ca728ace(_frontier_alt_26417, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_use_dense_26420, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_26417, 0))
                        else
                            _frontier_to_sparse_26421 = glam_release!(_frontier_to_sparse_26421, glam_args)
                        end
                    else
                        _frontier_in_dense_26419 = glam_release!(_frontier_in_dense_26419, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_60caf8ecae9a463da95695de260b921a(remaining, _degree_26400, k, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, remaining_count, frontier, finch_size(remaining, 0))
                        _degree_26400 = glam_release!(_degree_26400, glam_args)
                        _frontier_stored_26423 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_26420 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_use_dense_26420, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_5c9714940e514b40b0795d502a9f20a1(_frontier_stored_26423, frontier, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_26420)
                        _frontier_stored_26423 = glam_release!(_frontier_stored_26423, glam_args)
                        if _frontier_use_dense_26420[]
                            _frontier_alt_26417 = glam_release!(_frontier_alt_26417, glam_args)
                            _frontier_alt_26417 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_use_dense_26420, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_83bd8cd5c69e4026beecdb6a15a3f231(frontier, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_use_dense_26420, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_26417, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_26419 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9a49f27098584706b92310ae142f91d6(_frontier_use_dense_26420, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_26419)
                    _frontier_use_dense_26420 = glam_release!(_frontier_use_dense_26420, glam_args)
                else
                    _remaining_use_dense_26412 = glam_release!(_remaining_use_dense_26412, glam_args)
                    if _frontier_in_dense_26419[]
                        __remaining_alt_26409_stored_26449 = glam_dimension_size(_remaining_alt_26409, 0)
                        _push_pull_cost_26452 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_26453 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_26454 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _push_pull_condition_26454, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_dd4144bd5895474299798dcf3614fb21(_G_T_26428, __remaining_alt_26409_stored_26449, _frontier_alt_26417, __G_T_26448_stored_26450, G, _G_stored_26431, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26455_stored_26458, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_26452, _push_pull_cost_26453, _push_pull_condition_26454)
                        __remaining_alt_26409_stored_26449 = glam_release!(__remaining_alt_26409_stored_26449, glam_args)
                        _push_pull_cost_26452 = glam_release!(_push_pull_cost_26452, glam_args)
                        _push_pull_cost_26453 = glam_release!(_push_pull_cost_26453, glam_args)
                        if _push_pull_condition_26454[]
                            _push_pull_condition_26454 = glam_release!(_push_pull_condition_26454, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_26428, 0), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_f1f894ca7362404b93ca799034723299(_frontier_alt_26417, _G_T_26428, _remaining_alt_26409, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_stored_26431, _frontier_in_dense_26419, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_26417, 0), finch_size(_G_T_26428, 0))
                        else
                            _push_pull_condition_26454 = glam_release!(_push_pull_condition_26454, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_1059bbe5213f420da8656537a111cf53(_frontier_alt_26417, G, _remaining_alt_26409, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_in_dense_26419, _remaining_in_dense_26411, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_26417, 0), finch_size(G, 1))
                        end
                    else
                        __remaining_alt_26409_stored_26456 = glam_dimension_size(_remaining_alt_26409, 0)
                        _frontier_stored_26457 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_26460 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_26461 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_26462 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _push_pull_condition_26462, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_87d9462b6f3b4e37b2bb0f4362126359(_G_T_26428, __remaining_alt_26409_stored_26456, _frontier_stored_26457, __G_T_26455_stored_26458, G, _G_stored_26431, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_26460, _push_pull_cost_26461, _push_pull_condition_26462)
                        __remaining_alt_26409_stored_26456 = glam_release!(__remaining_alt_26409_stored_26456, glam_args)
                        _frontier_stored_26457 = glam_release!(_frontier_stored_26457, glam_args)
                        _push_pull_cost_26460 = glam_release!(_push_pull_cost_26460, glam_args)
                        _push_pull_cost_26461 = glam_release!(_push_pull_cost_26461, glam_args)
                        if _push_pull_condition_26462[]
                            _push_pull_condition_26462 = glam_release!(_push_pull_condition_26462, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_26428, 0), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_99c566d4ec1847d68ed9148c1960c3d7(frontier, _G_T_26428, _remaining_alt_26409, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_in_dense_26411, G, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_26428, 0))
                        else
                            _push_pull_condition_26462 = glam_release!(_push_pull_condition_26462, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_0f47c9713284402490bf4cdac692355a(frontier, G, _remaining_alt_26409, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_in_dense_26411, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_26400 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_26409, 0), ))
                    (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _degree_26400, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1f8c5126b95d48e099c985306da9be95(_remaining_alt_26409, degree, delta, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_in_dense_26411, G, decomp, frontier, k, remaining, remaining_count, _degree_26400, finch_size(_remaining_alt_26409, 0), finch_size(_degree_26400, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_26419[]
                        _frontier_in_dense_26419 = glam_release!(_frontier_in_dense_26419, glam_args)
                        _frontier_alt_26417 = glam_release!(_frontier_alt_26417, glam_args)
                        _frontier_alt_26417 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_26409, 0), ))
                        _frontier_nnz_26426 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_26424 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_26425 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_to_sparse_26425, _frontier_use_dense_26424, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_708fa680686047aaa2ded43363f43b22(_remaining_alt_26409, _degree_26400, k, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _remaining_in_dense_26411, G, decomp, degree, frontier, remaining, remaining_count, _frontier_alt_26417, _frontier_nnz_26426, _frontier_use_dense_26424, _frontier_to_sparse_26425, finch_size(_remaining_alt_26409, 0), finch_size(_frontier_alt_26417, 0))
                        _degree_26400 = glam_release!(_degree_26400, glam_args)
                        _frontier_nnz_26426 = glam_release!(_frontier_nnz_26426, glam_args)
                        if _frontier_to_sparse_26425[]
                            _frontier_to_sparse_26425 = glam_release!(_frontier_to_sparse_26425, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_26417, 0), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_use_dense_26424, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a8db81baeec44c9b82082a24ca728ace(_frontier_alt_26417, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_use_dense_26424, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_26417, 0))
                        else
                            _frontier_to_sparse_26425 = glam_release!(_frontier_to_sparse_26425, glam_args)
                        end
                    else
                        _frontier_in_dense_26419 = glam_release!(_frontier_in_dense_26419, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_26409, 0), ))
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_86b223c9490d4929bf4ba7c3e0a51eea(_remaining_alt_26409, _degree_26400, k, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _remaining_in_dense_26411, G, decomp, degree, remaining, remaining_count, frontier, finch_size(_remaining_alt_26409, 0))
                        _degree_26400 = glam_release!(_degree_26400, glam_args)
                        _frontier_stored_26427 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_26424 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_use_dense_26424, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_5c9714940e514b40b0795d502a9f20a1(_frontier_stored_26427, frontier, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_26424)
                        _frontier_stored_26427 = glam_release!(_frontier_stored_26427, glam_args)
                        if _frontier_use_dense_26424[]
                            _frontier_alt_26417 = glam_release!(_frontier_alt_26417, glam_args)
                            _frontier_alt_26417 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_use_dense_26424, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_83bd8cd5c69e4026beecdb6a15a3f231(frontier, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_use_dense_26424, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_26417, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_26419 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9a49f27098584706b92310ae142f91d6(_frontier_use_dense_26424, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_26419)
                    _frontier_use_dense_26424 = glam_release!(_frontier_use_dense_26424, glam_args)
                end
                if _frontier_in_dense_26419[]
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_0733d94a194f495298ee9fff1b76cb6a(_frontier_alt_26417, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_26417, 0))
                else
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_77b5c5697efa461a8a160faac6227579(frontier, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
                end
                _condition_26408 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _condition_26408, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_1e33e7b48b4e4b64b379faee9dad57b1(frontier_count, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_alt_26417, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_dense_26411, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_26408)
            end
            _condition_26408 = glam_release!(_condition_26408, glam_args)
            break
        end
        _condition_26408 = glam_release!(_condition_26408, glam_args)
        _remaining_in_alt_26416 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_in_dense_26419, _remaining_alt_26409, _remaining_in_alt_26416, G, decomp, degree, k, remaining, remaining_count, ) = kernel_9d9bdcd191e64aa083918b3ea8386c81(_remaining_in_dense_26411, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_in_dense_26419, _remaining_alt_26409, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_26416)
        _frontier_alt_26417 = glam_release!(_frontier_alt_26417, glam_args)
        _remaining_in_dense_26411 = glam_release!(_remaining_in_dense_26411, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_26416[]
            _remaining_in_alt_26416 = glam_release!(_remaining_in_alt_26416, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_26409, 0), ))
            (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_in_dense_26419, G, decomp, degree, k, remaining, remaining_count, ) = kernel_082e562dc7f34d3b928fa1ee06957b48(_remaining_alt_26409, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _frontier_in_dense_26419, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_26409, 0))
            _remaining_alt_26409 = glam_release!(_remaining_alt_26409, glam_args)
        else
            _remaining_in_alt_26416 = glam_release!(_remaining_in_alt_26416, glam_args)
            _remaining_alt_26409 = glam_release!(_remaining_alt_26409, glam_args)
        end
        if _frontier_in_dense_26419[]
            _frontier_in_dense_26419 = glam_release!(_frontier_in_dense_26419, glam_args)
        else
            _frontier_in_dense_26419 = glam_release!(_frontier_in_dense_26419, glam_args)
        end
        _condition_26407 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, _condition_26407, G, decomp, degree, k, remaining, remaining_count, ) = kernel_3e99dc38af52492592bc52c88cfcced2(remaining_count, __G_T_26428_stored_26430, __G_T_26435_stored_26436, __G_T_26441_stored_26443, __G_T_26448_stored_26450, __G_T_26455_stored_26458, _G_T_26428, _G_stored_26431, G, decomp, degree, k, remaining, _condition_26407)
    end
    _condition_26407 = glam_release!(_condition_26407, glam_args)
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
