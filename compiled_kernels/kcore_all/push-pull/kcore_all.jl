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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#23954 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#23954, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_512fe6a57aa1405ca8d9d1574a08ed92(v0,v1)
        v1 .= 0
        v1[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v0
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23956 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#23956, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_09b180b082264b1087c1e3152807e87c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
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
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23957 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#23959 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #condition#23957, #init_arg#23959, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_da554e497de94256a11de87399918e84(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#23957 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#23967 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #condition#23957, #init_arg#23967, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3333e284eafe484cbf611a79fbbfa542(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= true
        v18 .= 0
        v18[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v17,v10,v11,v12,v0,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#23957 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #condition#23957, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_354fec87be004e0887efb6018b12caa8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= false
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 5
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_count#23948 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_1bda4074e06643f59ee8bfa68db0b0de(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= (v0[] - v1[])
        for v30 = 1:v21
            v2[v30] &= !(v3[v30])
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v18,v2,v19
    end
end)

# block kernel 6
# arguments: #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#23978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#23981 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#23982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#23983 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #push_pull_condition#23983, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_bb38ab237ac942f4b681184ed6f10b5e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, delta, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3f6c80c07e86441483539b3185c5282f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, delta, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_d25bbb6a60074d10ba2df98f16b3bf4b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#23949 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23957 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #condition#23957, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_79b95d7f3a1646ca98d4ecd8f194a1cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v33)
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
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#23948 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_935935a1aa124076afe404a2e5ca0362(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 11
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#23963 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#23961 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#23962 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_to_sparse#23962, #remaining_use_dense#23961, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_66089d089ed441ef917bea92cd3fe459(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            v0[v30] &= !(v1[v30])
        end
        v17 .= 0
        for v31 = 1:v20
            v17[] += !isequal(v0[v31],false)
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > (0.01 * finch_size(v0,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v19,v18,v11,v12,v13,v14,v15,v0,v16
    end
end)

# block kernel 12
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#23961 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_use_dense#23961, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_dd585997475748f8bceb4cf9055abaea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_0f7caac97e334742b29fca993700f181(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 14
# arguments: #remaining_stored#23964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#23961 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_use_dense#23961, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_03e6faabf7a44b31b846c01e44ccbfdd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v18,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 15
# arguments: #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#23961 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_use_dense#23961, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_3c46b0b56f394ff8a71c612b3c4c4aea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v17,v16
    end
end)

# block kernel 16
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz#23963 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#23961 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#23962 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_to_sparse#23962, #remaining_use_dense#23961, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_136b597fda1042edbcdf8bc081e9551c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            v0[v30] &= !(v1[v30])
        end
        v17 .= 0
        for v31 = 1:v20
            v17[] += !isequal(v0[v31],false)
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > (0.01 * finch_size(v0,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v19,v18,v12,v13,v14,v1,v15,v0,v16
    end
end)

# block kernel 17
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#23961 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_use_dense#23961, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_dd585997475748f8bceb4cf9055abaea

# block kernel 18
# arguments: #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_9cef70eafc644f0c8d73d80a718379cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        for v27 = 1:v18
            v0[v27] &= !(v1[v27])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v1,v14,v15,v16
    end
end)

# block kernel 19
# arguments: #remaining_stored#23964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#23961 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_use_dense#23961, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_03e6faabf7a44b31b846c01e44ccbfdd

# block kernel 20
# arguments: #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#23961 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_use_dense#23961, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_3c46b0b56f394ff8a71c612b3c4c4aea

# block kernel 21
# arguments: #remaining_use_dense#23961 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, #remaining_use_dense#23961, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_a94f85c561d54d3c85f61a9f2dffd685(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v18,v0,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 22
# arguments: #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#23987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#23988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#23989 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #push_pull_condition#23989, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_5c9167b37eba4860a294a5cfc7e62545(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_1ae4121cac244dbf99546abadb51e4fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_bdba912ca9cd41e783b0a4fbc0613313(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_stored#23991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#23994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#23995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#23996 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #push_pull_condition#23996, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_0f4be807d2dd44c38e64c717aec19dcc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_4de7108b32334ea8bcdf587107dd6c6f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_9139a57617464835983ce50a44666a00(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#23949 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #degree#23949, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_60b84c0696fe4baf93fcde4d748e7033(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#23949 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#23971 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#23969 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#23970 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_to_sparse#23970, #frontier_use_dense#23969, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_7a40f3fe02f34ce38c2a9c1744554052(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
        v17 .= false
        for v32 = 1:v21
            v17[v32] <<Finch.initwrite(false)>>= Finch.and(v0[v32],(v1[v32] <= v2[]))
        end
        v18 .= 0
        for v33 = 1:v31
            v18[] += !isequal(v17[v33],false)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > (0.01 * finch_size(v17,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v3,v4,v5,v6,v7,v8,v9,v17,v20,v19,v10,v11,v12,v13,v14,v15,v2,v0,v16
    end
end)

# block kernel 30
# arguments: #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#23969 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_use_dense#23969, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_0d13f52929284de6a8f4856cb4fd541a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#23949 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_9e3f1d3818484ce8b2910212db9e19c7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #frontier_stored#23972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#23969 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_use_dense#23969, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e241c1468e1b412db7479319c3ed29c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v18,v10,v11,v12,v13,v14,v1,v15,v16,v17
    end
end)

# block kernel 33
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#23969 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_use_dense#23969, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_d9747ca3090c4f60b91288ff78d14a2c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            v17[v28] <<Finch.initwrite(false)>>= v0[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16
    end
end)

# block kernel 34
# arguments: #frontier_use_dense#23969 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_056274dfb58248f494a95b5c2159c25c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v18,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 35
# arguments: #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#23958_stored#23998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#24001 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24003 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #push_pull_condition#24003, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_487028ea0b7c4b23a3b9445218363ded(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_96ca529445e8481db3bc2eb73da9b0ab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_f622380199744452b57b12db406df160(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##remaining_alt#23958_stored#24005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#24009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24010 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24011 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #push_pull_condition#24011, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_062700851c004174b8bbe57db53f6e7e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_f8e055ed9b3841678245063e5f23b747(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_ad128948740f4c11aec7ca1642fb53da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#23949 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #degree#23949, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_4eb2a1f1352e415cad8d94f5c1bc3faf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31)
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
# arguments: #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#23949 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_nnz#23975 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#23973 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#23974 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_to_sparse#23974, #frontier_use_dense#23973, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_08c2190cf86f469486074f3e06a403f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v31)
        v17 .= false
        for v32 = 1:v21
            v17[v32] <<Finch.initwrite(false)>>= Finch.and(v0[v32],(v1[v32] <= v2[]))
        end
        v18 .= 0
        for v33 = 1:v31
            v18[] += !isequal(v17[v33],false)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > (0.01 * finch_size(v17,0)))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v3,v4,v5,v6,v7,v8,v9,v17,v20,v19,v0,v10,v11,v12,v13,v14,v2,v15,v16
    end
end)

# block kernel 43
# arguments: #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#23973 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_use_dense#23973, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_0d13f52929284de6a8f4856cb4fd541a

# block kernel 44
# arguments: #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #degree#23949 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_798c8c593caf4de29a966bfc195eca1f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #frontier_stored#23976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#23973 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_use_dense#23973, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_e241c1468e1b412db7479319c3ed29c1

# block kernel 46
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#23973 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_use_dense#23973, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_d9747ca3090c4f60b91288ff78d14a2c

# block kernel 47
# arguments: #frontier_use_dense#23973 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_056274dfb58248f494a95b5c2159c25c

# block kernel 48
# arguments: #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_e2f16644c99548339d8afc85eecf2ae5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v18,v15,v16,v17
    end
end)

# block kernel 49
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_15a6e71879e241e888e136aab0b9f118(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= 0
        for v29 = 1:v19
            v18[] += v0[v29]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v18,v15,v16,v17
    end
end)

# block kernel 50
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#23966 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#23957 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #condition#23957, #frontier_alt#23966, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_dense#23960, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_2bdfe2adc6904ea999246be824f6f333(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v4,v5,v6,v7,v19,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18
    end
end)

# block kernel 51
# arguments: #remaining_in_dense#23960 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#23965 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_in_dense#23968, #remaining_alt#23958, #remaining_in_alt#23965, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_a56e4551e8c24a0193c2a4b28e943467(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 52
# arguments: #remaining_alt#23958 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#23968 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #frontier_in_dense#23968, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_0ed8169d5caf4831b14bef6981addffe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v23 = 1:v15
            v14[v23] <<Finch.initwrite(false)>>= v0[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v13
    end
end)

# block kernel 53
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#23977_stored#23979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23984_stored#23985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23990_stored#23992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#23997_stored#23999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24004_stored#24007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#23977 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#23980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#23956 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#23977_stored#23979, ##G_T#23984_stored#23985, ##G_T#23990_stored#23992, ##G_T#23997_stored#23999, ##G_T#24004_stored#24007, #G_T#23977, #G_stored#23980, #condition#23956, G, decomp, degree, k, remaining, remaining_count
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
    Finch.@finch_kernel function kernel_134a7a0abec44a9e98fc80296c094903(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    local _init_arg_23954, decomp, degree, remaining, remaining_count, k, _condition_23956, _G_T_23977, _G_stored_23980, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, frontier, frontier_count, _condition_23957, _init_arg_23959, _remaining_alt_23958, _remaining_in_dense_23960, _init_arg_23967, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_count_23948, _frontier_stored_23978, _push_pull_cost_23981, _push_pull_cost_23982, _push_pull_condition_23983, delta, _degree_23949, _remaining_nnz_23963, _remaining_use_dense_23961, _remaining_to_sparse_23962, _remaining_stored_23964, _push_pull_cost_23987, _push_pull_cost_23988, _push_pull_condition_23989, _frontier_stored_23991, _push_pull_cost_23994, _push_pull_cost_23995, _push_pull_condition_23996, _frontier_nnz_23971, _frontier_use_dense_23969, _frontier_to_sparse_23970, _frontier_stored_23972, __remaining_alt_23958_stored_23998, _push_pull_cost_24001, _push_pull_cost_24002, _push_pull_condition_24003, __remaining_alt_23958_stored_24005, _frontier_stored_24006, _push_pull_cost_24009, _push_pull_cost_24010, _push_pull_condition_24011, _frontier_nnz_23975, _frontier_use_dense_23973, _frontier_to_sparse_23974, _frontier_stored_23976, _remaining_in_alt_23965
    glam_args = (G, )
    _init_arg_23954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_23954, G, ) = kernel_512fe6a57aa1405ca8d9d1574a08ed92(G, _init_arg_23954)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_23954[]))), Int(_init_arg_23954[])))
    _init_arg_23954 = glam_release!(_init_arg_23954, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_23956 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_23956, G, decomp, degree, k, remaining, remaining_count, ) = kernel_09b180b082264b1087c1e3152807e87c(G, decomp, degree, remaining, remaining_count, k, _condition_23956, finch_size(G, 0), finch_size(G, 1), finch_size(degree, 0), finch_size(remaining, 0))
    _G_T_23977 = glam_transpose(G, (1, 0,))
    _G_stored_23980 = glam_dimension_size(G, 1)
    __G_T_23977_stored_23979 = glam_dimension_size(_G_T_23977, 1)
    __G_T_23984_stored_23985 = glam_dimension_size(_G_T_23977, 1)
    __G_T_23990_stored_23992 = glam_dimension_size(_G_T_23977, 1)
    __G_T_23997_stored_23999 = glam_dimension_size(_G_T_23977, 1)
    __G_T_24004_stored_24007 = glam_dimension_size(_G_T_23977, 1)
    while _condition_23956[]
        _condition_23956 = glam_release!(_condition_23956, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_23957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_23959 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _condition_23957, _init_arg_23959, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_da554e497de94256a11de87399918e84(k, degree, remaining, decomp, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, G, remaining_count, frontier, frontier_count, _condition_23957, _init_arg_23959, finch_size(degree, 0), finch_size(remaining, 0), finch_size(frontier, 0))
        _remaining_alt_23958 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_23959[]))), Int(_init_arg_23959[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_23959[])), Finch.PlusOneVector(Int64[])))
        _init_arg_23959 = glam_release!(_init_arg_23959, glam_args)
        _remaining_in_dense_23960 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_23967 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _condition_23957, _init_arg_23967, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_3333e284eafe484cbf611a79fbbfa542(frontier, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _condition_23957, _remaining_alt_23958, G, decomp, degree, frontier_count, k, remaining, remaining_count, _remaining_in_dense_23960, _init_arg_23967)
        _frontier_alt_23966 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_23967[]))), Int(_init_arg_23967[])))
        _init_arg_23967 = glam_release!(_init_arg_23967, glam_args)
        _frontier_in_dense_23968 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _condition_23957, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_354fec87be004e0887efb6018b12caa8(__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _condition_23957, _frontier_alt_23966, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, _frontier_in_dense_23968)
        while _condition_23957[]
            _condition_23957 = glam_release!(_condition_23957, glam_args)
            _remaining_count_23948 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            glam_release!(remaining_count, glam_args)
            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1bda4074e06643f59ee8bfa68db0b0de(remaining_count, frontier_count, remaining, frontier, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, k, _remaining_count_23948, finch_size(frontier, 0))
            frontier_count = glam_release!(frontier_count, glam_args)
            _frontier_stored_23978 = glam_dimension_size(frontier, 0)
            _push_pull_cost_23981 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _push_pull_cost_23982 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _push_pull_condition_23983 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _push_pull_condition_23983, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_bb38ab237ac942f4b681184ed6f10b5e(_G_T_23977, remaining, _frontier_stored_23978, __G_T_23977_stored_23979, G, _G_stored_23980, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, decomp, degree, frontier, k, remaining_count, _push_pull_cost_23981, _push_pull_cost_23982, _push_pull_condition_23983)
            _frontier_stored_23978 = glam_release!(_frontier_stored_23978, glam_args)
            _push_pull_cost_23981 = glam_release!(_push_pull_cost_23981, glam_args)
            _push_pull_cost_23982 = glam_release!(_push_pull_cost_23982, glam_args)
            if _push_pull_condition_23983[]
                _push_pull_condition_23983 = glam_release!(_push_pull_condition_23983, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_23977, 0), ))
                (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_3f6c80c07e86441483539b3185c5282f(frontier, _G_T_23977, remaining, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_23977, 0))
                frontier = glam_release!(frontier, glam_args)
            else
                _push_pull_condition_23983 = glam_release!(_push_pull_condition_23983, glam_args)
                delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, delta, k, remaining, remaining_count, ) = kernel_d25bbb6a60074d10ba2df98f16b3bf4b(frontier, G, remaining, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                frontier = glam_release!(frontier, glam_args)
            end
            _degree_23949 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
            frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_23957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(degree, glam_args)
            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _condition_23957, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_79b95d7f3a1646ca98d4ecd8f194a1cd(remaining, degree, delta, k, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, remaining_count, _degree_23949, frontier, frontier_count, _condition_23957, finch_size(remaining, 0), finch_size(frontier, 0))
            delta = glam_release!(delta, glam_args)
            while _condition_23957[]
                _condition_23957 = glam_release!(_condition_23957, glam_args)
                _remaining_count_23948 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                glam_release!(remaining_count, glam_args)
                (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_935935a1aa124076afe404a2e5ca0362(remaining_count, frontier_count, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, _remaining_count_23948)
                frontier_count = glam_release!(frontier_count, glam_args)
                if _frontier_in_dense_23968[]
                    if _remaining_in_dense_23960[]
                        _remaining_in_dense_23960 = glam_release!(_remaining_in_dense_23960, glam_args)
                        _remaining_nnz_23963 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_23961 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_23962 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_to_sparse_23962, _remaining_use_dense_23961, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_66089d089ed441ef917bea92cd3fe459(remaining, _frontier_alt_23966, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_in_dense_23968, _remaining_alt_23958, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_23963, _remaining_use_dense_23961, _remaining_to_sparse_23962, finch_size(remaining, 0), finch_size(_frontier_alt_23966, 0))
                        _remaining_nnz_23963 = glam_release!(_remaining_nnz_23963, glam_args)
                        if _remaining_to_sparse_23962[]
                            _remaining_to_sparse_23962 = glam_release!(_remaining_to_sparse_23962, glam_args)
                            _remaining_alt_23958 = glam_release!(_remaining_alt_23958, glam_args)
                            _remaining_alt_23958 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_use_dense_23961, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_dd585997475748f8bceb4cf9055abaea(remaining, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_use_dense_23961, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_23958, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_23962 = glam_release!(_remaining_to_sparse_23962, glam_args)
                        end
                    else
                        _remaining_in_dense_23960 = glam_release!(_remaining_in_dense_23960, glam_args)
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0f7caac97e334742b29fca993700f181(_remaining_alt_23958, _frontier_alt_23966, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_in_dense_23968, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_frontier_alt_23966, 0))
                        _remaining_stored_23964 = glam_dimension_size(_remaining_alt_23958, 0)
                        _remaining_use_dense_23961 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_use_dense_23961, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_03e6faabf7a44b31b846c01e44ccbfdd(_remaining_stored_23964, _remaining_alt_23958, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_23961)
                        _remaining_stored_23964 = glam_release!(_remaining_stored_23964, glam_args)
                        if _remaining_use_dense_23961[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_23958, 0), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_use_dense_23961, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_3c46b0b56f394ff8a71c612b3c4c4aea(_remaining_alt_23958, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_use_dense_23961, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_23958, 0))
                        end
                    end
                else
                    if _remaining_in_dense_23960[]
                        _remaining_in_dense_23960 = glam_release!(_remaining_in_dense_23960, glam_args)
                        _remaining_nnz_23963 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _remaining_use_dense_23961 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_23962 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_to_sparse_23962, _remaining_use_dense_23961, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_136b597fda1042edbcdf8bc081e9551c(remaining, frontier, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, G, decomp, degree, k, remaining_count, _remaining_nnz_23963, _remaining_use_dense_23961, _remaining_to_sparse_23962, finch_size(remaining, 0), finch_size(frontier, 0))
                        _remaining_nnz_23963 = glam_release!(_remaining_nnz_23963, glam_args)
                        if _remaining_to_sparse_23962[]
                            _remaining_to_sparse_23962 = glam_release!(_remaining_to_sparse_23962, glam_args)
                            _remaining_alt_23958 = glam_release!(_remaining_alt_23958, glam_args)
                            _remaining_alt_23958 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_use_dense_23961, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_dd585997475748f8bceb4cf9055abaea(remaining, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_use_dense_23961, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_23958, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_23962 = glam_release!(_remaining_to_sparse_23962, glam_args)
                        end
                    else
                        _remaining_in_dense_23960 = glam_release!(_remaining_in_dense_23960, glam_args)
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9cef70eafc644f0c8d73d80a718379cc(_remaining_alt_23958, frontier, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, G, decomp, degree, k, remaining, remaining_count, finch_size(frontier, 0))
                        _remaining_stored_23964 = glam_dimension_size(_remaining_alt_23958, 0)
                        _remaining_use_dense_23961 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_use_dense_23961, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_03e6faabf7a44b31b846c01e44ccbfdd(_remaining_stored_23964, _remaining_alt_23958, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_use_dense_23961)
                        _remaining_stored_23964 = glam_release!(_remaining_stored_23964, glam_args)
                        if _remaining_use_dense_23961[]
                            remaining = glam_release!(remaining, glam_args)
                            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_23958, 0), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_use_dense_23961, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_3c46b0b56f394ff8a71c612b3c4c4aea(_remaining_alt_23958, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_use_dense_23961, G, decomp, degree, frontier, k, remaining_count, remaining, finch_size(_remaining_alt_23958, 0))
                        end
                    end
                end
                _remaining_in_dense_23960 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, _remaining_use_dense_23961, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a94f85c561d54d3c85f61a9f2dffd685(_remaining_use_dense_23961, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_23960)
                if _remaining_use_dense_23961[]
                    _remaining_use_dense_23961 = glam_release!(_remaining_use_dense_23961, glam_args)
                    if _frontier_in_dense_23968[]
                        _push_pull_cost_23987 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_23988 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_23989 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _push_pull_condition_23989, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_5c9167b37eba4860a294a5cfc7e62545(_G_T_23977, remaining, _frontier_alt_23966, __G_T_23984_stored_23985, G, _G_stored_23980, __G_T_23977_stored_23979, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, decomp, degree, frontier, k, remaining_count, _push_pull_cost_23987, _push_pull_cost_23988, _push_pull_condition_23989)
                        _push_pull_cost_23987 = glam_release!(_push_pull_cost_23987, glam_args)
                        _push_pull_cost_23988 = glam_release!(_push_pull_cost_23988, glam_args)
                        if _push_pull_condition_23989[]
                            _push_pull_condition_23989 = glam_release!(_push_pull_condition_23989, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_23977, 0), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_1ae4121cac244dbf99546abadb51e4fc(_frontier_alt_23966, _G_T_23977, remaining, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_stored_23980, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_23966, 0), finch_size(_G_T_23977, 0))
                        else
                            _push_pull_condition_23989 = glam_release!(_push_pull_condition_23989, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_bdba912ca9cd41e783b0a4fbc0613313(_frontier_alt_23966, G, remaining, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_23966, 0), finch_size(G, 1))
                        end
                    else
                        _frontier_stored_23991 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_23994 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_23995 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_23996 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _push_pull_condition_23996, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0f4be807d2dd44c38e64c717aec19dcc(_G_T_23977, remaining, _frontier_stored_23991, __G_T_23990_stored_23992, G, _G_stored_23980, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, decomp, degree, frontier, k, remaining_count, _push_pull_cost_23994, _push_pull_cost_23995, _push_pull_condition_23996)
                        _frontier_stored_23991 = glam_release!(_frontier_stored_23991, glam_args)
                        _push_pull_cost_23994 = glam_release!(_push_pull_cost_23994, glam_args)
                        _push_pull_cost_23995 = glam_release!(_push_pull_cost_23995, glam_args)
                        if _push_pull_condition_23996[]
                            _push_pull_condition_23996 = glam_release!(_push_pull_condition_23996, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_23977, 0), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_4de7108b32334ea8bcdf587107dd6c6f(frontier, _G_T_23977, remaining, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_23977, 0))
                        else
                            _push_pull_condition_23996 = glam_release!(_push_pull_condition_23996, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_9139a57617464835983ce50a44666a00(frontier, G, remaining, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_23949 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                    (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _degree_23949, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_60b84c0696fe4baf93fcde4d748e7033(remaining, degree, delta, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, frontier, k, remaining_count, _degree_23949, finch_size(remaining, 0), finch_size(_degree_23949, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_23968[]
                        _frontier_in_dense_23968 = glam_release!(_frontier_in_dense_23968, glam_args)
                        _frontier_alt_23966 = glam_release!(_frontier_alt_23966, glam_args)
                        _frontier_alt_23966 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                        _frontier_nnz_23971 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_23969 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_23970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_to_sparse_23970, _frontier_use_dense_23969, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_7a40f3fe02f34ce38c2a9c1744554052(remaining, _degree_23949, k, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, remaining_count, _frontier_alt_23966, _frontier_nnz_23971, _frontier_use_dense_23969, _frontier_to_sparse_23970, finch_size(remaining, 0), finch_size(_frontier_alt_23966, 0))
                        _degree_23949 = glam_release!(_degree_23949, glam_args)
                        _frontier_nnz_23971 = glam_release!(_frontier_nnz_23971, glam_args)
                        if _frontier_to_sparse_23970[]
                            _frontier_to_sparse_23970 = glam_release!(_frontier_to_sparse_23970, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_23966, 0), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_use_dense_23969, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0d13f52929284de6a8f4856cb4fd541a(_frontier_alt_23966, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_use_dense_23969, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_23966, 0))
                        else
                            _frontier_to_sparse_23970 = glam_release!(_frontier_to_sparse_23970, glam_args)
                        end
                    else
                        _frontier_in_dense_23968 = glam_release!(_frontier_in_dense_23968, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_9e3f1d3818484ce8b2910212db9e19c7(remaining, _degree_23949, k, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, remaining_count, frontier, finch_size(remaining, 0))
                        _degree_23949 = glam_release!(_degree_23949, glam_args)
                        _frontier_stored_23972 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_23969 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_use_dense_23969, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e241c1468e1b412db7479319c3ed29c1(_frontier_stored_23972, frontier, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_23969)
                        _frontier_stored_23972 = glam_release!(_frontier_stored_23972, glam_args)
                        if _frontier_use_dense_23969[]
                            _frontier_alt_23966 = glam_release!(_frontier_alt_23966, glam_args)
                            _frontier_alt_23966 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_use_dense_23969, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d9747ca3090c4f60b91288ff78d14a2c(frontier, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_use_dense_23969, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_23966, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_23968 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_056274dfb58248f494a95b5c2159c25c(_frontier_use_dense_23969, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_23968)
                    _frontier_use_dense_23969 = glam_release!(_frontier_use_dense_23969, glam_args)
                else
                    _remaining_use_dense_23961 = glam_release!(_remaining_use_dense_23961, glam_args)
                    if _frontier_in_dense_23968[]
                        __remaining_alt_23958_stored_23998 = glam_dimension_size(_remaining_alt_23958, 0)
                        _push_pull_cost_24001 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_24002 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_24003 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _push_pull_condition_24003, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_487028ea0b7c4b23a3b9445218363ded(_G_T_23977, __remaining_alt_23958_stored_23998, _frontier_alt_23966, __G_T_23997_stored_23999, G, _G_stored_23980, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_24004_stored_24007, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_24001, _push_pull_cost_24002, _push_pull_condition_24003)
                        __remaining_alt_23958_stored_23998 = glam_release!(__remaining_alt_23958_stored_23998, glam_args)
                        _push_pull_cost_24001 = glam_release!(_push_pull_cost_24001, glam_args)
                        _push_pull_cost_24002 = glam_release!(_push_pull_cost_24002, glam_args)
                        if _push_pull_condition_24003[]
                            _push_pull_condition_24003 = glam_release!(_push_pull_condition_24003, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_23977, 0), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_96ca529445e8481db3bc2eb73da9b0ab(_frontier_alt_23966, _G_T_23977, _remaining_alt_23958, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_stored_23980, _frontier_in_dense_23968, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_23966, 0), finch_size(_G_T_23977, 0))
                        else
                            _push_pull_condition_24003 = glam_release!(_push_pull_condition_24003, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_f622380199744452b57b12db406df160(_frontier_alt_23966, G, _remaining_alt_23958, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_in_dense_23968, _remaining_in_dense_23960, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_23966, 0), finch_size(G, 1))
                        end
                    else
                        __remaining_alt_23958_stored_24005 = glam_dimension_size(_remaining_alt_23958, 0)
                        _frontier_stored_24006 = glam_dimension_size(frontier, 0)
                        _push_pull_cost_24009 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_cost_24010 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _push_pull_condition_24011 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _push_pull_condition_24011, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_062700851c004174b8bbe57db53f6e7e(_G_T_23977, __remaining_alt_23958_stored_24005, _frontier_stored_24006, __G_T_24004_stored_24007, G, _G_stored_23980, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_24009, _push_pull_cost_24010, _push_pull_condition_24011)
                        __remaining_alt_23958_stored_24005 = glam_release!(__remaining_alt_23958_stored_24005, glam_args)
                        _frontier_stored_24006 = glam_release!(_frontier_stored_24006, glam_args)
                        _push_pull_cost_24009 = glam_release!(_push_pull_cost_24009, glam_args)
                        _push_pull_cost_24010 = glam_release!(_push_pull_cost_24010, glam_args)
                        if _push_pull_condition_24011[]
                            _push_pull_condition_24011 = glam_release!(_push_pull_condition_24011, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_23977, 0), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_f8e055ed9b3841678245063e5f23b747(frontier, _G_T_23977, _remaining_alt_23958, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_in_dense_23960, G, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_23977, 0))
                        else
                            _push_pull_condition_24011 = glam_release!(_push_pull_condition_24011, glam_args)
                            delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_ad128948740f4c11aec7ca1642fb53da(frontier, G, _remaining_alt_23958, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_in_dense_23960, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                        end
                    end
                    _degree_23949 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_23958, 0), ))
                    (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _degree_23949, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_4eb2a1f1352e415cad8d94f5c1bc3faf(_remaining_alt_23958, degree, delta, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_in_dense_23960, G, decomp, frontier, k, remaining, remaining_count, _degree_23949, finch_size(_remaining_alt_23958, 0), finch_size(_degree_23949, 0))
                    delta = glam_release!(delta, glam_args)
                    if _frontier_in_dense_23968[]
                        _frontier_in_dense_23968 = glam_release!(_frontier_in_dense_23968, glam_args)
                        _frontier_alt_23966 = glam_release!(_frontier_alt_23966, glam_args)
                        _frontier_alt_23966 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_23958, 0), ))
                        _frontier_nnz_23975 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _frontier_use_dense_23973 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _frontier_to_sparse_23974 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_to_sparse_23974, _frontier_use_dense_23973, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_08c2190cf86f469486074f3e06a403f3(_remaining_alt_23958, _degree_23949, k, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _remaining_in_dense_23960, G, decomp, degree, frontier, remaining, remaining_count, _frontier_alt_23966, _frontier_nnz_23975, _frontier_use_dense_23973, _frontier_to_sparse_23974, finch_size(_remaining_alt_23958, 0), finch_size(_frontier_alt_23966, 0))
                        _degree_23949 = glam_release!(_degree_23949, glam_args)
                        _frontier_nnz_23975 = glam_release!(_frontier_nnz_23975, glam_args)
                        if _frontier_to_sparse_23974[]
                            _frontier_to_sparse_23974 = glam_release!(_frontier_to_sparse_23974, glam_args)
                            frontier = glam_release!(frontier, glam_args)
                            frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_23966, 0), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_use_dense_23973, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_0d13f52929284de6a8f4856cb4fd541a(_frontier_alt_23966, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_use_dense_23973, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_23966, 0))
                        else
                            _frontier_to_sparse_23974 = glam_release!(_frontier_to_sparse_23974, glam_args)
                        end
                    else
                        _frontier_in_dense_23968 = glam_release!(_frontier_in_dense_23968, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_23958, 0), ))
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_798c8c593caf4de29a966bfc195eca1f(_remaining_alt_23958, _degree_23949, k, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _remaining_in_dense_23960, G, decomp, degree, remaining, remaining_count, frontier, finch_size(_remaining_alt_23958, 0))
                        _degree_23949 = glam_release!(_degree_23949, glam_args)
                        _frontier_stored_23976 = glam_dimension_size(frontier, 0)
                        _frontier_use_dense_23973 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_use_dense_23973, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_e241c1468e1b412db7479319c3ed29c1(_frontier_stored_23976, frontier, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, k, remaining, remaining_count, _frontier_use_dense_23973)
                        _frontier_stored_23976 = glam_release!(_frontier_stored_23976, glam_args)
                        if _frontier_use_dense_23973[]
                            _frontier_alt_23966 = glam_release!(_frontier_alt_23966, glam_args)
                            _frontier_alt_23966 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(frontier, 0), ))
                            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_use_dense_23973, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d9747ca3090c4f60b91288ff78d14a2c(frontier, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_use_dense_23973, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, k, remaining, remaining_count, _frontier_alt_23966, finch_size(frontier, 0))
                        end
                    end
                    _frontier_in_dense_23968 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_056274dfb58248f494a95b5c2159c25c(_frontier_use_dense_23973, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_23968)
                    _frontier_use_dense_23973 = glam_release!(_frontier_use_dense_23973, glam_args)
                end
                if _frontier_in_dense_23968[]
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_e2f16644c99548339d8afc85eecf2ae5(_frontier_alt_23966, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_23966, 0))
                else
                    frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_15a6e71879e241e888e136aab0b9f118(frontier, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
                end
                _condition_23957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _condition_23957, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_2bdfe2adc6904ea999246be824f6f333(frontier_count, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_alt_23966, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_dense_23960, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_23957)
            end
            _condition_23957 = glam_release!(_condition_23957, glam_args)
            break
        end
        _condition_23957 = glam_release!(_condition_23957, glam_args)
        _remaining_in_alt_23965 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_in_dense_23968, _remaining_alt_23958, _remaining_in_alt_23965, G, decomp, degree, k, remaining, remaining_count, ) = kernel_a56e4551e8c24a0193c2a4b28e943467(_remaining_in_dense_23960, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_in_dense_23968, _remaining_alt_23958, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_23965)
        _frontier_alt_23966 = glam_release!(_frontier_alt_23966, glam_args)
        _remaining_in_dense_23960 = glam_release!(_remaining_in_dense_23960, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_23965[]
            _remaining_in_alt_23965 = glam_release!(_remaining_in_alt_23965, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_23958, 0), ))
            (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_in_dense_23968, G, decomp, degree, k, remaining, remaining_count, ) = kernel_0ed8169d5caf4831b14bef6981addffe(_remaining_alt_23958, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _frontier_in_dense_23968, G, decomp, degree, k, remaining_count, remaining, finch_size(_remaining_alt_23958, 0))
            _remaining_alt_23958 = glam_release!(_remaining_alt_23958, glam_args)
        else
            _remaining_in_alt_23965 = glam_release!(_remaining_in_alt_23965, glam_args)
            _remaining_alt_23958 = glam_release!(_remaining_alt_23958, glam_args)
        end
        if _frontier_in_dense_23968[]
            _frontier_in_dense_23968 = glam_release!(_frontier_in_dense_23968, glam_args)
        else
            _frontier_in_dense_23968 = glam_release!(_frontier_in_dense_23968, glam_args)
        end
        _condition_23956 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, _condition_23956, G, decomp, degree, k, remaining, remaining_count, ) = kernel_134a7a0abec44a9e98fc80296c094903(remaining_count, __G_T_23977_stored_23979, __G_T_23984_stored_23985, __G_T_23990_stored_23992, __G_T_23997_stored_23999, __G_T_24004_stored_24007, _G_T_23977, _G_stored_23980, G, decomp, degree, k, remaining, _condition_23956)
    end
    _condition_23956 = glam_release!(_condition_23956, glam_args)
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
