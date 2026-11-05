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

# block kernel 0
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#43070 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#43070, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_0bcdbc08992d48bdb79348bffd2f5721(v0,v1)
        v1 .= 0
        v1[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#43072 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#43072, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_20c6aacd2efc4d0a895373d4e8afd9e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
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
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 0
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v4[] > 0)
        return v6,v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 2
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#43073 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#43075 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #condition#43073, #init_arg#43075, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_c440e7968e614620b5052d2abcff6c41(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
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
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v4,v5,v6,v7,v8,v9,v10,v15,v16,v11,v3,v1,v13,v14,v0,v2,v12
    end
end)

# block kernel 3
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#43073 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#43083 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #condition#43073, #init_arg#43083, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_dd4e5103e3bc49d6866d3fedf1274f04(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= true
        v18 .= 0
        v18[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v17,v10,v11,v12,v0,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#43073 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #condition#43073, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_271b696f14de4594be98b24a41e94e47(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= false
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 5
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_count#43064 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_a0183ec263594499bcd835ad37a3bd54(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= (v0[] - v1[])
        for v30 = 1:v21
            v2[v30] &= !(v3[v30])
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v2,v19
    end
end)

# block kernel 6
# arguments: #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#43094 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#43097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#43098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#43099 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #push_pull_condition#43099, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_2e03b515a1834c8bb099e8270d1069d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v3,v6,v7,v8,v9,v0,v5,v10,v11,v21,v12,v13,v4,v14,v15,v16,v17,v1,v18
    end
end)

# block kernel 7
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, delta, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_ac688c9f70b94fb8adb94c3e9e9b1621(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, delta, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_fc6f9c74e137477daea03dc888a76b9c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#43065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#43073 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #condition#43073, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_ab83dd3ae8884f79868c243713a5f19e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v33)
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
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#43064 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e91a01e59d694683a630dd1c9ff9870b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 11
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#43079 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#43077 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#43078 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_to_sparse#43078, #remaining_use_dense#43077, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_145087023da44154994127a4f007d132(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            v0[v30] &= !(v1[v30])
        end
        v17 .= 0
        for v31 = 1:v20
            v17[] += !isequal(v0[v31],false)
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > (0.1 * finch_size(v0,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v19,v18,v11,v12,v13,v14,v15,v0,v16
    end
end)

# block kernel 12
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#43077 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_use_dense#43077, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e45e743eb0f141368e1b39ab5e16098f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_541547142cc249ef95333a1f0dd4d741(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 14
# arguments: #remaining_stored#43080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#43077 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_use_dense#43077, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_ae31d89c52c44c78a197d7dd06beb529(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v18,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 15
# arguments: #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#43077 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_use_dense#43077, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_0ecfc26be5324195a99405e1da6c5167(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v17,v16
    end
end)

# block kernel 16
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#43079 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#43077 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#43078 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_to_sparse#43078, #remaining_use_dense#43077, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_c957409e0e1d4ad0b8a7cc5713cde24c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            v0[v30] &= !(v1[v30])
        end
        v17 .= 0
        for v31 = 1:v20
            v17[] += !isequal(v0[v31],false)
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > (0.1 * finch_size(v0,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v19,v18,v12,v13,v14,v1,v15,v0,v16
    end
end)

# block kernel 17
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#43077 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_use_dense#43077, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_e45e743eb0f141368e1b39ab5e16098f

# block kernel 18
# arguments: #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_cefa402f936b4ef680a0a5492b60cae4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v1,v14,v15,v16
    end
end)

# block kernel 19
# arguments: #remaining_stored#43080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#43077 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_use_dense#43077, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_ae31d89c52c44c78a197d7dd06beb529

# block kernel 20
# arguments: #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#43077 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_use_dense#43077, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_0ecfc26be5324195a99405e1da6c5167

# block kernel 21
# arguments: #remaining_use_dense#43077 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, #remaining_use_dense#43077, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_83132d48368c41fcbd152a27eb75230d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v18,v0,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 22
# arguments: #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#43103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#43104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#43105 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #push_pull_condition#43105, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_d7c75fa5306b4d6182f7cab8f27f5b3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v3,v7,v8,v9,v0,v5,v2,v10,v20,v11,v12,v4,v13,v14,v15,v16,v1,v17
    end
end)

# block kernel 23
# arguments: #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_4542adde9ad84f0986c5dceb5e1653e6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e82ebb90a6de46868fcc7c2b82bc7906(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#43107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#43110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#43111 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#43112 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #push_pull_condition#43112, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_a9ec7e49089c4f969b8a7285d22ed355(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v6,v7,v3,v8,v9,v0,v5,v10,v11,v21,v12,v13,v4,v14,v15,v16,v17,v1,v18
    end
end)

# block kernel 26
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_80bcd317b6de4cdfbc7e50f1b4f5a24f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_9465d4bf8bde4eaf84ebb61ba9078c85(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#43065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #degree#43065, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_db6dc5e915144692ae861be433417a72(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#43065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#43087 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#43085 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#43086 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_to_sparse#43086, #frontier_use_dense#43085, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_c2218f3a278548909bf7deff50861a76(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
        v17 .= false
        for v32 = 1:v21
            v17[v32] <<Finch.initwrite(false)>>= Finch.and(v0[v32],(v1[v32] <= v2[]))
        end
        v18 .= 0
        for v33 = 1:v31
            v18[] += !isequal(v17[v33],false)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > (0.1 * finch_size(v17,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v3,v4,v5,v6,v7,v8,v9,v17,v20,v19,v10,v11,v12,v13,v14,v15,v2,v0,v16
    end
end)

# block kernel 30
# arguments: #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#43085 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_use_dense#43085, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_f0697e686da0401b99a31c5383970008(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#43065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_91776037ac5247a5aed9d47dd2016d0b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #frontier_stored#43088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#43085 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_use_dense#43085, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_2b578df8c857482e955f3acb9832eeb1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v18,v10,v11,v12,v13,v14,v1,v15,v16,v17
    end
end)

# block kernel 33
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#43085 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_use_dense#43085, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_fbbd19416be2461e93150d6192213dca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16
    end
end)

# block kernel 34
# arguments: #frontier_use_dense#43085 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_41c4f80b00674f9b870c341a5cbe0b80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 35
# arguments: #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#43074_stored#43114 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#43117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#43118 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#43119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #push_pull_condition#43119, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_622f79b2b8894b1db33a42eadb8a0a0c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(finch_size(v2,0),v3[]),1))
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v19[] <= v20[])
        return v6,v7,v8,v3,v9,v0,v5,v2,v10,v21,v11,v12,v4,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 36
# arguments: #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_ebc65414c0a24e9eaac0848138d7523a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_2733fd54b97f4dd485829c63d43f2a97(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#43074_stored#43121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#43122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#43125 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#43126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#43127 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #push_pull_condition#43127, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_920378f2ff004c9988743500906ebc12(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        v20[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),v1[]),1) * max(min(v2[],v3[]),1))
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],v1[]),1))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v20[] <= v21[])
        return v6,v7,v8,v9,v3,v0,v5,v10,v11,v22,v12,v13,v4,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 39
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3f1b88303fbe4491a8a0b9e42f4b955f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_ade16a2ad60c449aa96cb93b494c4306(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#43065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #degree#43065, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_1a05a7eac7894a3f866f38dd539aa832(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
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
# arguments: #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#43065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#43091 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#43089 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#43090 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_to_sparse#43090, #frontier_use_dense#43089, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_ada5205d41294ceb925487c952ed4c03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
        v17 .= false
        for v32 = 1:v21
            v17[v32] <<Finch.initwrite(false)>>= Finch.and(v0[v32],(v1[v32] <= v2[]))
        end
        v18 .= 0
        for v33 = 1:v31
            v18[] += !isequal(v17[v33],false)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > (0.1 * finch_size(v17,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v3,v4,v5,v6,v7,v8,v9,v17,v20,v19,v0,v10,v11,v12,v13,v14,v2,v15,v16
    end
end)

# block kernel 43
# arguments: #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#43089 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_use_dense#43089, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_f0697e686da0401b99a31c5383970008

# block kernel 44
# arguments: #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#43065 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_428517ccbc36458a9df340349e8ce3a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #frontier_stored#43092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#43089 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_use_dense#43089, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_2b578df8c857482e955f3acb9832eeb1

# block kernel 46
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#43089 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_use_dense#43089, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_fbbd19416be2461e93150d6192213dca

# block kernel 47
# arguments: #frontier_use_dense#43089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_41c4f80b00674f9b870c341a5cbe0b80

# block kernel 48
# arguments: #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3850e4622ddb4773883a9f894543e187(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v18,v15,v16,v17
    end
end)

# block kernel 49
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_126974d99b534d808e27953588a7b770(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v18,v15,v16,v17
    end
end)

# block kernel 50
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#43082 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#43073 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #condition#43073, #frontier_alt#43082, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_dense#43076, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_eea537b1f4344bffae3d2ab173327828(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v4,v5,v6,v7,v19,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18
    end
end)

# block kernel 51
# arguments: #remaining_in_dense#43076 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#43081 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_in_dense#43084, #remaining_alt#43074, #remaining_in_alt#43081, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_4ebb6fd52773496888e79d15b306dd3e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 52
# arguments: #remaining_alt#43074 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#43084 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #frontier_in_dense#43084, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_28fc16a9e3b941f395233ac7aef6e6d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v23 = 1:v15
            v14[v23] <<Finch.initwrite(false)>>= v0[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v13
    end
end)

# block kernel 53
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#43093_stored#43095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43100_stored#43101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43106_stored#43108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43113_stored#43115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#43120_stored#43123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#43093 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#43096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#43072 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#43093_stored#43095, ##G_T#43100_stored#43101, ##G_T#43106_stored#43108, ##G_T#43113_stored#43115, ##G_T#43120_stored#43123, #G_T#43093, #G_stored#43096, #condition#43072, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_b5534aa47ecd4ab28cb609b691e79f51(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v4,v5,v6,v7,v13,v8,v9,v10,v11,v12,v0
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))

function kcore_all(G)
    local _init_arg_43070, decomp, degree, remaining, remaining_count, k, _condition_43072, _G_T_43093, _G_stored_43096, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, frontier, frontier_count, _condition_43073, _init_arg_43075, _remaining_alt_43074, _remaining_in_dense_43076, _init_arg_43083, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_count_43064, _frontier_stored_43094, _push_pull_cost_43097, _push_pull_cost_43098, _push_pull_condition_43099, delta, _degree_43065, _remaining_nnz_43079, _remaining_use_dense_43077, _remaining_to_sparse_43078, _remaining_stored_43080, _push_pull_cost_43103, _push_pull_cost_43104, _push_pull_condition_43105, _frontier_stored_43107, _push_pull_cost_43110, _push_pull_cost_43111, _push_pull_condition_43112, _frontier_nnz_43087, _frontier_use_dense_43085, _frontier_to_sparse_43086, _frontier_stored_43088, __remaining_alt_43074_stored_43114, _push_pull_cost_43117, _push_pull_cost_43118, _push_pull_condition_43119, __remaining_alt_43074_stored_43121, _frontier_stored_43122, _push_pull_cost_43125, _push_pull_cost_43126, _push_pull_condition_43127, _frontier_nnz_43091, _frontier_use_dense_43089, _frontier_to_sparse_43090, _frontier_stored_43092, _remaining_in_alt_43081
    glam_args = (G, )
    _init_arg_43070 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_43070, G, ) = kernel_0bcdbc08992d48bdb79348bffd2f5721(G, _init_arg_43070)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_43070[]))), Int(_init_arg_43070[])))
    _init_arg_43070 = glam_release!(_init_arg_43070, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_43072 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_43072, G, decomp, degree, k, remaining, remaining_count, ) = kernel_20c6aacd2efc4d0a895373d4e8afd9e1(G, decomp, degree, remaining, remaining_count, k, _condition_43072, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0))
    _G_T_43093 = glam_transpose(G, (1, 0,))
    _G_stored_43096 = glam_dimension_size(G, 1)
    __G_T_43093_stored_43095 = glam_dimension_size(_G_T_43093, 1)
    __G_T_43100_stored_43101 = glam_dimension_size(_G_T_43093, 1)
    __G_T_43106_stored_43108 = glam_dimension_size(_G_T_43093, 1)
    __G_T_43113_stored_43115 = glam_dimension_size(_G_T_43093, 1)
    __G_T_43120_stored_43123 = glam_dimension_size(_G_T_43093, 1)
    while _condition_43072[]
        _condition_43072 = glam_release!(_condition_43072, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_43073 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_43075 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _condition_43073, _init_arg_43075, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_c440e7968e614620b5052d2abcff6c41(k, degree, remaining, decomp, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, G, remaining_count, frontier, frontier_count, _condition_43073, _init_arg_43075, finch_size(degree, 0), finch_size(remaining, 0), finch_size(frontier, 0))
        _remaining_alt_43074 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_43075[]))), Int(_init_arg_43075[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_43075[])), Finch.PlusOneVector(Int64[])))
        _init_arg_43075 = glam_release!(_init_arg_43075, glam_args)
        _remaining_in_dense_43076 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_43083 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _condition_43073, _init_arg_43083, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_dd4e5103e3bc49d6866d3fedf1274f04(frontier, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _condition_43073, _remaining_alt_43074, G, decomp, degree, frontier_count, k, remaining, remaining_count, _remaining_in_dense_43076, _init_arg_43083)
        _frontier_alt_43082 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_43083[]))), Int(_init_arg_43083[])))
        _init_arg_43083 = glam_release!(_init_arg_43083, glam_args)
        _frontier_in_dense_43084 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _condition_43073, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_271b696f14de4594be98b24a41e94e47(__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _condition_43073, _frontier_alt_43082, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, _frontier_in_dense_43084)
        while _condition_43073[]
            _condition_43073 = glam_release!(_condition_43073, glam_args)
            _remaining_count_43064 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            glam_release!(remaining_count, glam_args)
            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a0183ec263594499bcd835ad37a3bd54(remaining_count, frontier_count, remaining, frontier, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, k, _remaining_count_43064, finch_size(frontier, 0))
            frontier_count = glam_release!(frontier_count, glam_args)
            _frontier_stored_43094 = glam_dimension_size(frontier, 0)
            _push_pull_cost_43097 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _push_pull_cost_43098 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _push_pull_condition_43099 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _push_pull_condition_43099, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_2e03b515a1834c8bb099e8270d1069d2(_G_T_43093, remaining, _frontier_stored_43094, __G_T_43093_stored_43095, G, _G_stored_43096, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, decomp, degree, frontier, k, remaining_count, _push_pull_cost_43097, _push_pull_cost_43098, _push_pull_condition_43099)
            _frontier_stored_43094 = glam_release!(_frontier_stored_43094, glam_args)
            _push_pull_cost_43097 = glam_release!(_push_pull_cost_43097, glam_args)
            _push_pull_cost_43098 = glam_release!(_push_pull_cost_43098, glam_args)
            if _push_pull_condition_43099[]
                _push_pull_condition_43099 = glam_release!(_push_pull_condition_43099, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_43093, 0), ))
                (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_ac688c9f70b94fb8adb94c3e9e9b1621(frontier, _G_T_43093, remaining, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_43093, 0))
                frontier = glam_release!(frontier, glam_args)
            else
                _push_pull_condition_43099 = glam_release!(_push_pull_condition_43099, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_fc6f9c74e137477daea03dc888a76b9c(frontier, G, remaining, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                frontier = glam_release!(frontier, glam_args)
            end
            _degree_43065 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
            frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_43073 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(degree, glam_args)
            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _condition_43073, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_ab83dd3ae8884f79868c243713a5f19e(remaining, degree, delta, k, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, remaining_count, _degree_43065, frontier, frontier_count, _condition_43073, finch_size(remaining, 0), finch_size(frontier, 0))
            delta = glam_release!(delta, glam_args)
            while _condition_43073[]
                _condition_43073 = glam_release!(_condition_43073, glam_args)
                _remaining_count_43064 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                glam_release!(remaining_count, glam_args)
                (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e91a01e59d694683a630dd1c9ff9870b(remaining_count, frontier_count, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, _remaining_count_43064)
                frontier_count = glam_release!(frontier_count, glam_args)
                if _frontier_in_dense_43084[]
                    if _remaining_in_dense_43076[]
                        _remaining_in_dense_43076 = glam_release!(_remaining_in_dense_43076, glam_args)
                        _remaining_nnz_43079 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_43077 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_43078 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_to_sparse_43078, _remaining_use_dense_43077, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_145087023da44154994127a4f007d132(remaining, _frontier_alt_43082, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_in_dense_43084, _remaining_alt_43074, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_43079, _remaining_use_dense_43077, _remaining_to_sparse_43078, finch_size(remaining, 0), finch_size(_frontier_alt_43082, 0))
                        _remaining_nnz_43079 = glam_release!(_remaining_nnz_43079, glam_args)
                        if _remaining_to_sparse_43078[]
                            _remaining_to_sparse_43078 = glam_release!(_remaining_to_sparse_43078, glam_args)
                            _remaining_alt_43074 = glam_release!(_remaining_alt_43074, glam_args)
                            _remaining_alt_43074 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_use_dense_43077, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e45e743eb0f141368e1b39ab5e16098f(remaining, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_use_dense_43077, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_43074, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_43078 = glam_release!(_remaining_to_sparse_43078, glam_args)
                        end
                    else
                        _remaining_in_dense_43076 = glam_release!(_remaining_in_dense_43076, glam_args)
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_541547142cc249ef95333a1f0dd4d741(_remaining_alt_43074, _frontier_alt_43082, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_in_dense_43084, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_frontier_alt_43082, 0))
                        _remaining_stored_43080 = glam_dimension_size(_remaining_alt_43074, 0)
                        _remaining_use_dense_43077 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_use_dense_43077, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_ae31d89c52c44c78a197d7dd06beb529(_remaining_stored_43080, _remaining_alt_43074, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_43077)
                        _remaining_stored_43080 = glam_release!(_remaining_stored_43080, glam_args)
                        if _remaining_use_dense_43077[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_43074, 0), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_use_dense_43077, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0ecfc26be5324195a99405e1da6c5167(_remaining_alt_43074, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_use_dense_43077, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_43074, 0))
                        end
                    end
                else
                    if _remaining_in_dense_43076[]
                        _remaining_in_dense_43076 = glam_release!(_remaining_in_dense_43076, glam_args)
                        _remaining_nnz_43079 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_43077 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_43078 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_to_sparse_43078, _remaining_use_dense_43077, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c957409e0e1d4ad0b8a7cc5713cde24c(remaining, frontier, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, G, decomp, degree, k, remaining_count, _remaining_nnz_43079, _remaining_use_dense_43077, _remaining_to_sparse_43078, finch_size(remaining, 0), finch_size(frontier, 0))
                        _remaining_nnz_43079 = glam_release!(_remaining_nnz_43079, glam_args)
                        if _remaining_to_sparse_43078[]
                            _remaining_to_sparse_43078 = glam_release!(_remaining_to_sparse_43078, glam_args)
                            _remaining_alt_43074 = glam_release!(_remaining_alt_43074, glam_args)
                            _remaining_alt_43074 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_use_dense_43077, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e45e743eb0f141368e1b39ab5e16098f(remaining, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_use_dense_43077, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_43074, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_43078 = glam_release!(_remaining_to_sparse_43078, glam_args)
                        end
                    else
                        _remaining_in_dense_43076 = glam_release!(_remaining_in_dense_43076, glam_args)
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_cefa402f936b4ef680a0a5492b60cae4(_remaining_alt_43074, frontier, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, G, decomp, degree, k, remaining, remaining_count, finch_size(frontier, 0))
                        _remaining_stored_43080 = glam_dimension_size(_remaining_alt_43074, 0)
                        _remaining_use_dense_43077 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_use_dense_43077, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_ae31d89c52c44c78a197d7dd06beb529(_remaining_stored_43080, _remaining_alt_43074, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_43077)
                        _remaining_stored_43080 = glam_release!(_remaining_stored_43080, glam_args)
                        if _remaining_use_dense_43077[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_43074, 0), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_use_dense_43077, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0ecfc26be5324195a99405e1da6c5167(_remaining_alt_43074, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_use_dense_43077, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_43074, 0))
                        end
                    end
                end
                _remaining_in_dense_43076 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, _remaining_use_dense_43077, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_83132d48368c41fcbd152a27eb75230d(_remaining_use_dense_43077, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_43076)
                if _remaining_use_dense_43077[]
                    _remaining_use_dense_43077 = glam_release!(_remaining_use_dense_43077, glam_args)
                    if _frontier_in_dense_43084[]
                        _push_pull_cost_43103 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_43104 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_43105 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _push_pull_condition_43105, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d7c75fa5306b4d6182f7cab8f27f5b3f(_G_T_43093, remaining, _frontier_alt_43082, __G_T_43100_stored_43101, G, _G_stored_43096, __G_T_43093_stored_43095, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, decomp, degree, frontier, k, remaining_count, _push_pull_cost_43103, _push_pull_cost_43104, _push_pull_condition_43105)
                        _push_pull_cost_43103 = glam_release!(_push_pull_cost_43103, glam_args)
                        _push_pull_cost_43104 = glam_release!(_push_pull_cost_43104, glam_args)
                        if _push_pull_condition_43105[]
                            _push_pull_condition_43105 = glam_release!(_push_pull_condition_43105, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_43093, 0), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_4542adde9ad84f0986c5dceb5e1653e6(_frontier_alt_43082, _G_T_43093, remaining, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_stored_43096, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_43082, 0), finch_size(_G_T_43093, 0))
                        else
                            _push_pull_condition_43105 = glam_release!(_push_pull_condition_43105, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_e82ebb90a6de46868fcc7c2b82bc7906(_frontier_alt_43082, G, remaining, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_43082, 0), finch_size(G, 1))
                        end
                    else
                        _frontier_stored_43107 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_43110 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_43111 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_43112 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _push_pull_condition_43112, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a9ec7e49089c4f969b8a7285d22ed355(_G_T_43093, remaining, _frontier_stored_43107, __G_T_43106_stored_43108, G, _G_stored_43096, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, decomp, degree, frontier, k, remaining_count, _push_pull_cost_43110, _push_pull_cost_43111, _push_pull_condition_43112)
                        _frontier_stored_43107 = glam_release!(_frontier_stored_43107, glam_args)
                        _push_pull_cost_43110 = glam_release!(_push_pull_cost_43110, glam_args)
                        _push_pull_cost_43111 = glam_release!(_push_pull_cost_43111, glam_args)
                        if _push_pull_condition_43112[]
                            _push_pull_condition_43112 = glam_release!(_push_pull_condition_43112, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_43093, 0), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_80bcd317b6de4cdfbc7e50f1b4f5a24f(frontier, _G_T_43093, remaining, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_43093, 0))
                        else
                            _push_pull_condition_43112 = glam_release!(_push_pull_condition_43112, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_9465d4bf8bde4eaf84ebb61ba9078c85(frontier, G, remaining, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_43065 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                    (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _degree_43065, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_db6dc5e915144692ae861be433417a72(remaining, degree, delta, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, frontier, k, remaining_count, _degree_43065, finch_size(remaining, 0), finch_size(_degree_43065, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_43084[]
                        _frontier_in_dense_43084 = glam_release!(_frontier_in_dense_43084, glam_args)
                        _frontier_alt_43082 = glam_release!(_frontier_alt_43082, glam_args)
                        _frontier_alt_43082 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                        _frontier_nnz_43087 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_43085 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_43086 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_to_sparse_43086, _frontier_use_dense_43085, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c2218f3a278548909bf7deff50861a76(remaining, _degree_43065, k, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, remaining_count, _frontier_alt_43082, _frontier_nnz_43087, _frontier_use_dense_43085, _frontier_to_sparse_43086, finch_size(remaining, 0), finch_size(_frontier_alt_43082, 0))
                        _degree_43065 = glam_release!(_degree_43065, glam_args)
                        _frontier_nnz_43087 = glam_release!(_frontier_nnz_43087, glam_args)
                        if _frontier_to_sparse_43086[]
                            _frontier_to_sparse_43086 = glam_release!(_frontier_to_sparse_43086, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_43082, 0), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_use_dense_43085, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f0697e686da0401b99a31c5383970008(_frontier_alt_43082, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_use_dense_43085, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_43082, 0))
                        else
                            _frontier_to_sparse_43086 = glam_release!(_frontier_to_sparse_43086, glam_args)
                        end
                    else
                        _frontier_in_dense_43084 = glam_release!(_frontier_in_dense_43084, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_91776037ac5247a5aed9d47dd2016d0b(remaining, _degree_43065, k, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, remaining_count, frontier, finch_size(remaining, 0))
                        _degree_43065 = glam_release!(_degree_43065, glam_args)
                        _frontier_stored_43088 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_43085 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_use_dense_43085, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_2b578df8c857482e955f3acb9832eeb1(_frontier_stored_43088, frontier, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_43085)
                        _frontier_stored_43088 = glam_release!(_frontier_stored_43088, glam_args)
                        if _frontier_use_dense_43085[]
                            _frontier_alt_43082 = glam_release!(_frontier_alt_43082, glam_args)
                            _frontier_alt_43082 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_use_dense_43085, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_fbbd19416be2461e93150d6192213dca(frontier, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_use_dense_43085, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_43082, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_43084 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_41c4f80b00674f9b870c341a5cbe0b80(_frontier_use_dense_43085, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_43084)
                    _frontier_use_dense_43085 = glam_release!(_frontier_use_dense_43085, glam_args)
                else
                    _remaining_use_dense_43077 = glam_release!(_remaining_use_dense_43077, glam_args)
                    if _frontier_in_dense_43084[]
                        __remaining_alt_43074_stored_43114 = glam_dimension_size(_remaining_alt_43074, 0)
                        _push_pull_cost_43117 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_43118 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_43119 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _push_pull_condition_43119, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_622f79b2b8894b1db33a42eadb8a0a0c(_G_T_43093, __remaining_alt_43074_stored_43114, _frontier_alt_43082, __G_T_43113_stored_43115, G, _G_stored_43096, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43120_stored_43123, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_43117, _push_pull_cost_43118, _push_pull_condition_43119)
                        __remaining_alt_43074_stored_43114 = glam_release!(__remaining_alt_43074_stored_43114, glam_args)
                        _push_pull_cost_43117 = glam_release!(_push_pull_cost_43117, glam_args)
                        _push_pull_cost_43118 = glam_release!(_push_pull_cost_43118, glam_args)
                        if _push_pull_condition_43119[]
                            _push_pull_condition_43119 = glam_release!(_push_pull_condition_43119, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_43093, 0), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_ebc65414c0a24e9eaac0848138d7523a(_frontier_alt_43082, _G_T_43093, _remaining_alt_43074, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_stored_43096, _frontier_in_dense_43084, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_43082, 0), finch_size(_G_T_43093, 0))
                        else
                            _push_pull_condition_43119 = glam_release!(_push_pull_condition_43119, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_2733fd54b97f4dd485829c63d43f2a97(_frontier_alt_43082, G, _remaining_alt_43074, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_in_dense_43084, _remaining_in_dense_43076, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_43082, 0), finch_size(G, 1))
                        end
                    else
                        __remaining_alt_43074_stored_43121 = glam_dimension_size(_remaining_alt_43074, 0)
                        _frontier_stored_43122 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_43125 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_43126 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_43127 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _push_pull_condition_43127, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_920378f2ff004c9988743500906ebc12(_G_T_43093, __remaining_alt_43074_stored_43121, _frontier_stored_43122, __G_T_43120_stored_43123, G, _G_stored_43096, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_43125, _push_pull_cost_43126, _push_pull_condition_43127)
                        __remaining_alt_43074_stored_43121 = glam_release!(__remaining_alt_43074_stored_43121, glam_args)
                        _frontier_stored_43122 = glam_release!(_frontier_stored_43122, glam_args)
                        _push_pull_cost_43125 = glam_release!(_push_pull_cost_43125, glam_args)
                        _push_pull_cost_43126 = glam_release!(_push_pull_cost_43126, glam_args)
                        if _push_pull_condition_43127[]
                            _push_pull_condition_43127 = glam_release!(_push_pull_condition_43127, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_43093, 0), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_3f1b88303fbe4491a8a0b9e42f4b955f(frontier, _G_T_43093, _remaining_alt_43074, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_in_dense_43076, G, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_43093, 0))
                        else
                            _push_pull_condition_43127 = glam_release!(_push_pull_condition_43127, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_ade16a2ad60c449aa96cb93b494c4306(frontier, G, _remaining_alt_43074, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_in_dense_43076, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_43065 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_43074, 0), ))
                    (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _degree_43065, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1a05a7eac7894a3f866f38dd539aa832(_remaining_alt_43074, degree, delta, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_in_dense_43076, G, decomp, frontier, k, remaining, remaining_count, _degree_43065, finch_size(_remaining_alt_43074, 0), finch_size(_degree_43065, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_43084[]
                        _frontier_in_dense_43084 = glam_release!(_frontier_in_dense_43084, glam_args)
                        _frontier_alt_43082 = glam_release!(_frontier_alt_43082, glam_args)
                        _frontier_alt_43082 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_43074, 0), ))
                        _frontier_nnz_43091 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_43089 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_43090 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_to_sparse_43090, _frontier_use_dense_43089, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_ada5205d41294ceb925487c952ed4c03(_remaining_alt_43074, _degree_43065, k, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _remaining_in_dense_43076, G, decomp, degree, frontier, remaining, remaining_count, _frontier_alt_43082, _frontier_nnz_43091, _frontier_use_dense_43089, _frontier_to_sparse_43090, finch_size(_remaining_alt_43074, 0), finch_size(_frontier_alt_43082, 0))
                        _degree_43065 = glam_release!(_degree_43065, glam_args)
                        _frontier_nnz_43091 = glam_release!(_frontier_nnz_43091, glam_args)
                        if _frontier_to_sparse_43090[]
                            _frontier_to_sparse_43090 = glam_release!(_frontier_to_sparse_43090, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_43082, 0), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_use_dense_43089, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f0697e686da0401b99a31c5383970008(_frontier_alt_43082, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_use_dense_43089, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_43082, 0))
                        else
                            _frontier_to_sparse_43090 = glam_release!(_frontier_to_sparse_43090, glam_args)
                        end
                    else
                        _frontier_in_dense_43084 = glam_release!(_frontier_in_dense_43084, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_43074, 0), ))
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_428517ccbc36458a9df340349e8ce3a9(_remaining_alt_43074, _degree_43065, k, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _remaining_in_dense_43076, G, decomp, degree, remaining, remaining_count, frontier, finch_size(_remaining_alt_43074, 0))
                        _degree_43065 = glam_release!(_degree_43065, glam_args)
                        _frontier_stored_43092 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_43089 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_use_dense_43089, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_2b578df8c857482e955f3acb9832eeb1(_frontier_stored_43092, frontier, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_43089)
                        _frontier_stored_43092 = glam_release!(_frontier_stored_43092, glam_args)
                        if _frontier_use_dense_43089[]
                            _frontier_alt_43082 = glam_release!(_frontier_alt_43082, glam_args)
                            _frontier_alt_43082 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_use_dense_43089, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_fbbd19416be2461e93150d6192213dca(frontier, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_use_dense_43089, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_43082, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_43084 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_41c4f80b00674f9b870c341a5cbe0b80(_frontier_use_dense_43089, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_43084)
                    _frontier_use_dense_43089 = glam_release!(_frontier_use_dense_43089, glam_args)
                end
                if _frontier_in_dense_43084[]
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_3850e4622ddb4773883a9f894543e187(_frontier_alt_43082, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_43082, 0))
                else
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_126974d99b534d808e27953588a7b770(frontier, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
                end
                _condition_43073 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _condition_43073, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_eea537b1f4344bffae3d2ab173327828(frontier_count, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_alt_43082, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_dense_43076, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_43073)
            end
            _condition_43073 = glam_release!(_condition_43073, glam_args)
            break
        end
        _condition_43073 = glam_release!(_condition_43073, glam_args)
        _remaining_in_alt_43081 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_in_dense_43084, _remaining_alt_43074, _remaining_in_alt_43081, G, decomp, degree, k, remaining, remaining_count, ) = kernel_4ebb6fd52773496888e79d15b306dd3e(_remaining_in_dense_43076, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_in_dense_43084, _remaining_alt_43074, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_43081)
        _frontier_alt_43082 = glam_release!(_frontier_alt_43082, glam_args)
        _remaining_in_dense_43076 = glam_release!(_remaining_in_dense_43076, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_43081[]
            _remaining_in_alt_43081 = glam_release!(_remaining_in_alt_43081, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_43074, 0), ))
            (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_in_dense_43084, G, decomp, degree, k, remaining, remaining_count, ) = kernel_28fc16a9e3b941f395233ac7aef6e6d2(_remaining_alt_43074, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _frontier_in_dense_43084, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_43074, 0))
            _remaining_alt_43074 = glam_release!(_remaining_alt_43074, glam_args)
        else
            _remaining_in_alt_43081 = glam_release!(_remaining_in_alt_43081, glam_args)
            _remaining_alt_43074 = glam_release!(_remaining_alt_43074, glam_args)
        end
        if _frontier_in_dense_43084[]
            _frontier_in_dense_43084 = glam_release!(_frontier_in_dense_43084, glam_args)
        else
            _frontier_in_dense_43084 = glam_release!(_frontier_in_dense_43084, glam_args)
        end
        _condition_43072 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, _condition_43072, G, decomp, degree, k, remaining, remaining_count, ) = kernel_b5534aa47ecd4ab28cb609b691e79f51(remaining_count, __G_T_43093_stored_43095, __G_T_43100_stored_43101, __G_T_43106_stored_43108, __G_T_43113_stored_43115, __G_T_43120_stored_43123, _G_T_43093, _G_stored_43096, G, decomp, degree, k, remaining, _condition_43072)
    end
    _condition_43072 = glam_release!(_condition_43072, glam_args)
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
