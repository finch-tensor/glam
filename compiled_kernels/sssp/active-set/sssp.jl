module Glam_sssp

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#15274 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#15277_nnz#15284, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #init_arg#15274, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_0c56c53f8c7d425281a9c4ec4798fcdb(v0,v1,v2,v3,v4,v5,v6)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v6,v0,v5
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#15333 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15277_nnz#15284, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #changed#15333, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a9c90d5beefc43b2bfb9e91b0530310a(v0,v1,v2,v3,v4,v5,v6,v7)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v2,v3,v4,v5,v7,v0,v6
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#15278 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#15277_nnz#15284, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #D_prev#15276, #init_arg#15278, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = 1
    Finch.@finch_kernel function kernel_81232c50fb8844eea6c9bdd1a21744ae(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v12 = 1:v8
            v6[v12] <<Finch.initwrite(Inf)>>= v0[v12]
        end
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v6,v7,v0,v5
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#15280 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#15277_nnz#15284, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #D_prev#15276, #init_arg#15280, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = 1
        v12 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_c3f0d347dbf540cd99a509291573ca7d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12,v15)
        v8 .= Inf
        for v16 = 1:v10
            if !isequal(v0[v16],Inf)
                for v17 = 1:v12
                    v8[v17] <<min>>= (v0[v16] + v1[v17,v16])
                end
            end
        end
        for v18 = 1:v15
            v0[v18] <<min>>= v8[v18]
        end
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v3,v4,v5,v6,v7,v9,v0,v1
    end
end)

# block kernel 4
# arguments: ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#15313 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15277_alt#15279, ##active#15277_in_dense#15281, ##active#15277_nnz#15284, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #D_prev#15276, #changed#15313, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_95e6a33e96de4d6f91374574f7bc8596(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= true
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= true
        return v0,v8,v1,v2,v3,v4,v5,v9,v6,v7
    end
end)

# block kernel 5
# arguments: #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#15287 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15277_alt#15279, ##active#15277_in_dense#15281, ##active#15277_nnz#15284, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #D_prev#15276, #active#15277, #changed#15287, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v15 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_eb985905c8b844a5a2cc99af4bbac518(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v15,v17,v18)
        v9 .= Inf
        for v19 = 1:v12
            v9[v19] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v19],v1[v19]),v1[v19],Inf)
        end
        for v20 = 1:v17
            if !isequal(v9[v20],Inf)
                v0[v20] := v1[v20]
            end
        end
        v10 .= Inf
        for v21 = 1:v17
            if !isequal(v9[v21],Inf)
                for v22 = 1:v15
                    v10[v22] <<min>>= (v9[v21] + v2[v22,v21])
                end
            end
        end
        for v23 = 1:v18
            v1[v23] <<min>>= v10[v23]
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= true
        return v3,v4,v5,v6,v7,v8,v0,v9,v11,v1,v10,v2
    end
end)

# block kernel 6
# arguments: ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#15277_alt#15279_prev#15288 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#15277_in_dense#15281_prev#15291 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_nnz#15284_prev#15293 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#15277_stored#15285_prev#15295 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#15277_to_sparse#15283_prev#15297 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_use_dense#15282_prev#15299 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#15276_prev#15301 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_prev#15304 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15307 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#15310 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ###active#15277_alt#15279_prev#15288, ###active#15277_in_dense#15281_prev#15291, ###active#15277_nnz#15284_prev#15293, ###active#15277_stored#15285_prev#15295, ###active#15277_to_sparse#15283_prev#15297, ###active#15277_use_dense#15282_prev#15299, ##D_prev#15276_prev#15301, ##active#15277_alt#15279, ##active#15277_in_dense#15281, ##active#15277_nnz#15284, ##active#15277_prev#15304, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, #D_new_prev#15310, #D_prev#15276, #D_prev#15307, #active#15277, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_deae33823a774ec58cbde79056194c8a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v11 .= Inf
        for v33 = 1:v21
            if !isequal(v0[v33],Inf)
                v11[v33] <<Finch.initwrite(Inf)>>= v0[v33]
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v1[]
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= v2[]
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= v3[]
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v4[]
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v5[]
        v17 .= Inf
        for v34 = 1:v22
            v17[v34] <<Finch.initwrite(Inf)>>= v6[v34]
        end
        v18 .= Inf
        for v35 = 1:v23
            v18[v35] <<Finch.initwrite(Inf)>>= v7[v35]
        end
        v19 .= Inf
        for v36 = 1:v24
            v19[v36] <<Finch.initwrite(Inf)>>= v8[v36]
        end
        v20 .= Inf
        for v37 = 1:v25
            v20[v37] <<Finch.initwrite(Inf)>>= v9[v37]
        end
        return v11,v12,v13,v14,v15,v16,v17,v0,v1,v2,v18,v3,v4,v20,v6,v19,v7,v8,v10
    end
end)

# block kernel 7
# arguments: #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###active#15277_alt#15279_prev#15288 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#15277_in_dense#15281_prev#15291 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_nnz#15284_prev#15293 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#15277_stored#15285_prev#15295 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#15277_to_sparse#15283_prev#15297 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_use_dense#15282_prev#15299 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#15276_prev#15301 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15277_prev#15304 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#15310 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15307 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#15277_alt#15279_prev#15288, ###active#15277_in_dense#15281_prev#15291, ###active#15277_nnz#15284_prev#15293, ###active#15277_stored#15285_prev#15295, ###active#15277_to_sparse#15283_prev#15297, ###active#15277_use_dense#15282_prev#15299, ##D_prev#15276_prev#15301, ##active#15277_alt#15279, ##active#15277_nnz#15284, ##active#15277_prev#15304, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #D_new_prev#15310, #D_prev#15276, #D_prev#15307, #active#15277, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_06f8943a0a824a199b7158c91da3c6aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v29)
        v15 .= Inf
        for v30 = 1:v19
            v15[v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v30],v1[v30]),v1[v30],Inf)
        end
        v16 .= 0
        for v31 = 1:v29
            v16[] += !isequal(v15[v31],Inf)
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * finch_size(v15,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v18,v17,v12,v0,v13,v15,v1,v14
    end
end)

# block kernel 8
# arguments: #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###active#15277_alt#15279_prev#15288 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#15277_in_dense#15281_prev#15291 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_nnz#15284_prev#15293 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#15277_stored#15285_prev#15295 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#15277_to_sparse#15283_prev#15297 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_use_dense#15282_prev#15299 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#15276_prev#15301 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_prev#15304 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#15310 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15307 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###active#15277_alt#15279_prev#15288, ###active#15277_in_dense#15281_prev#15291, ###active#15277_nnz#15284_prev#15293, ###active#15277_stored#15285_prev#15295, ###active#15277_to_sparse#15283_prev#15297, ###active#15277_use_dense#15282_prev#15299, ##D_prev#15276_prev#15301, ##active#15277_alt#15279, ##active#15277_nnz#15284, ##active#15277_prev#15304, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #D_new_prev#15310, #D_prev#15276, #D_prev#15307, #active#15277, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = 1
    Finch.@finch_kernel function kernel_c510c9d2fe4a4ec8b1d947c5a8784d03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= Inf
        for v30 = 1:v19
            if !isequal(v0[v30],Inf)
                v18[v30] <<Finch.initwrite(Inf)>>= v0[v30]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17
    end
end)

# block kernel 9
# arguments: #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###active#15277_alt#15279_prev#15288 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#15277_in_dense#15281_prev#15291 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_nnz#15284_prev#15293 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#15277_stored#15285_prev#15295 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#15277_to_sparse#15283_prev#15297 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_use_dense#15282_prev#15299 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#15276_prev#15301 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_prev#15304 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#15310 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15307 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###active#15277_alt#15279_prev#15288, ###active#15277_in_dense#15281_prev#15291, ###active#15277_nnz#15284_prev#15293, ###active#15277_stored#15285_prev#15295, ###active#15277_to_sparse#15283_prev#15297, ###active#15277_use_dense#15282_prev#15299, ##D_prev#15276_prev#15301, ##active#15277_alt#15279, ##active#15277_nnz#15284, ##active#15277_prev#15304, ##active#15277_to_sparse#15283, #D_new_prev#15310, #D_prev#15276, #D_prev#15307, #active#15277, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_e368b1d1c54f440581ca71a8a78f1370(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v28 = 1:v17
            if !isequal(ifelse(!isequal(v0[v28],v1[v28]),v1[v28],Inf),Inf)
                v16[v28] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v28],v1[v28]),v1[v28],Inf)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v0,v13,v14,v1,v15
    end
end)

# block kernel 10
# arguments: ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#15277_alt#15279_prev#15288 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#15277_in_dense#15281_prev#15291 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_nnz#15284_prev#15293 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#15277_stored#15285_prev#15295 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#15277_to_sparse#15283_prev#15297 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_use_dense#15282_prev#15299 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#15276_prev#15301 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_prev#15304 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#15310 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15307 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#15277_alt#15279_prev#15288, ###active#15277_in_dense#15281_prev#15291, ###active#15277_nnz#15284_prev#15293, ###active#15277_stored#15285_prev#15295, ###active#15277_to_sparse#15283_prev#15297, ###active#15277_use_dense#15282_prev#15299, ##D_prev#15276_prev#15301, ##active#15277_alt#15279, ##active#15277_nnz#15284, ##active#15277_prev#15304, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #D_new_prev#15310, #D_prev#15276, #D_prev#15307, #active#15277, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_86a10aa36bc046efa0b952626cd045c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v0,v11,v18,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 11
# arguments: ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#15277_alt#15279_prev#15288 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#15277_in_dense#15281_prev#15291 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_nnz#15284_prev#15293 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#15277_stored#15285_prev#15295 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#15277_to_sparse#15283_prev#15297 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_use_dense#15282_prev#15299 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#15276_prev#15301 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_prev#15304 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#15310 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15307 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ###active#15277_alt#15279_prev#15288, ###active#15277_in_dense#15281_prev#15291, ###active#15277_nnz#15284_prev#15293, ###active#15277_stored#15285_prev#15295, ###active#15277_to_sparse#15283_prev#15297, ###active#15277_use_dense#15282_prev#15299, ##D_prev#15276_prev#15301, ##active#15277_alt#15279, ##active#15277_nnz#15284, ##active#15277_prev#15304, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #D_new_prev#15310, #D_prev#15276, #D_prev#15307, #active#15277, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = 1
    Finch.@finch_kernel function kernel_b10374f6734f4a3cad268704c52a41bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= Inf
        for v30 = 1:v19
            v18[v30] <<Finch.initwrite(Inf)>>= v0[v30]
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15,v18,v16,v17
    end
end)

# block kernel 12
# arguments: ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_alt#15279_prev#15288 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#15277_in_dense#15281_prev#15291 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_nnz#15284_prev#15293 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#15277_stored#15285_prev#15295 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#15277_to_sparse#15283_prev#15297 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_use_dense#15282_prev#15299 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#15276_prev#15301 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_prev#15304 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#15310 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15307 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#15277_alt#15279_prev#15288, ###active#15277_in_dense#15281_prev#15291, ###active#15277_nnz#15284_prev#15293, ###active#15277_stored#15285_prev#15295, ###active#15277_to_sparse#15283_prev#15297, ###active#15277_use_dense#15282_prev#15299, ##D_prev#15276_prev#15301, ##active#15277_alt#15279, ##active#15277_in_dense#15281, ##active#15277_nnz#15284, ##active#15277_prev#15304, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #D_new_prev#15310, #D_prev#15276, #D_prev#15307, #active#15277, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8ef6c133798b46cda4464e6eb615d779(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 13
# arguments: #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#15277_alt#15279_prev#15288 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#15277_in_dense#15281_prev#15291 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_nnz#15284_prev#15293 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#15277_stored#15285_prev#15295 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#15277_to_sparse#15283_prev#15297 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_use_dense#15282_prev#15299 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#15276_prev#15301 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_prev#15304 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#15310 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15307 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ###active#15277_alt#15279_prev#15288, ###active#15277_in_dense#15281_prev#15291, ###active#15277_nnz#15284_prev#15293, ###active#15277_stored#15285_prev#15295, ###active#15277_to_sparse#15283_prev#15297, ###active#15277_use_dense#15282_prev#15299, ##D_prev#15276_prev#15301, ##active#15277_alt#15279, ##active#15277_in_dense#15281, ##active#15277_nnz#15284, ##active#15277_prev#15304, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #D_new_prev#15310, #D_prev#15276, #D_prev#15307, #active#15277, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_690a6e1fa4e0496e99de1caee26b1bbe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v25)
        for v33 = 1:v21
            if !isequal(v0[v33],Inf)
                v2[v33] := v1[v33]
            end
        end
        v20 .= Inf
        for v34 = 1:v21
            if !isequal(v0[v34],Inf)
                for v35 = 1:v25
                    v20[v35] <<min>>= (v0[v34] + v3[v35,v34])
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v2,v19,v0,v1,v20,v3
    end
end)

# block kernel 14
# arguments: ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#15277_alt#15279_prev#15288 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#15277_in_dense#15281_prev#15291 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_nnz#15284_prev#15293 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#15277_stored#15285_prev#15295 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#15277_to_sparse#15283_prev#15297 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_use_dense#15282_prev#15299 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#15276_prev#15301 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_prev#15304 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#15310 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15307 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ###active#15277_alt#15279_prev#15288, ###active#15277_in_dense#15281_prev#15291, ###active#15277_nnz#15284_prev#15293, ###active#15277_stored#15285_prev#15295, ###active#15277_to_sparse#15283_prev#15297, ###active#15277_use_dense#15282_prev#15299, ##D_prev#15276_prev#15301, ##active#15277_alt#15279, ##active#15277_in_dense#15281, ##active#15277_nnz#15284, ##active#15277_prev#15304, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #D_new_prev#15310, #D_prev#15276, #D_prev#15307, #active#15277, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_e7dd6bdcf6b7457a8127146bb9f023d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v25)
        for v33 = 1:v21
            if !isequal(v0[v33],Inf)
                v2[v33] := v1[v33]
            end
        end
        v20 .= Inf
        for v34 = 1:v21
            if !isequal(v0[v34],Inf)
                for v35 = 1:v25
                    v20[v35] <<min>>= (v0[v34] + v3[v35,v34])
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v2,v18,v19,v1,v20,v3
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#15277_alt#15279_prev#15288 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_in_dense#15281_prev#15291 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#15277_nnz#15284_prev#15293 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#15277_stored#15285_prev#15295 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_to_sparse#15283_prev#15297 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_use_dense#15282_prev#15299 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15276_prev#15301 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_prev#15304 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15307 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#15310 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#15277_alt#15279_changed#15290 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_in_dense#15281_changed#15292 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_nnz#15284_changed#15294 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_stored#15285_changed#15296 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_to_sparse#15283_changed#15298 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#15277_use_dense#15282_changed#15300 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#15276_changed#15303 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_changed#15306 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#15309 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#15312 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#15287 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15277_alt#15279, ##active#15277_in_dense#15281, ##active#15277_nnz#15284, ##active#15277_stored#15285, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #D_prev#15276, #active#15277, #changed#15287, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = 1
        v33 = 1
        v34 = 1
        v36 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_85ff132a9b3e4842b8fd378d558c3eac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v36,v38)
        for v44 = 1:v33
            v0[v44] <<min>>= v1[v44]
        end
        v21 .= false
        for v45 = 1:v34
            v21[] |= !isequal(v2[v45],v3[v45])
        end
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !isequal(v4[],v5[])
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !isequal(v6[],v7[])
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !isequal(v8[],v9[])
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !isequal(v10[],v11[])
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= !isequal(v12[],v13[])
        v27 .= false
        for v46 = 1:v36
            v27[] |= !isequal(v14[v46],v15[v46])
        end
        v28 .= false
        for v47 = 1:v38
            v28[] |= !isequal(v16[v47],v17[v47])
        end
        v29 .= false
        for v48 = 1:v32
            v29[] |= !isequal(v0[v48],v18[v48])
        end
        v30 .= false
        for v49 = 1:v33
            v30[] |= !isequal(v1[v49],v19[v49])
        end
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(v21[],v22[]),v23[]),v24[]),v25[]),v26[]),v27[]),v28[]),v29[]),v30[])
        return v2,v4,v6,v8,v10,v12,v14,v16,v31,v0,v1,v20
    end
end)

# block kernel 16
# arguments: ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_in_alt#15286 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15277_in_alt#15286, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6fb38a019e624b3fb6519d148a429eea(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))

function sssp(G, source)
    local _init_arg_15274, __active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, D, _changed_15333, _D_prev_15276, _init_arg_15278, _active_15277, D_new, _init_arg_15280, __active_15277_alt_15279, __active_15277_in_dense_15281, _changed_15313, _changed_15287, ___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_prev_15304, _D_prev_15307, _D_new_prev_15310, ___active_15277_alt_15279_changed_15290, ___active_15277_in_dense_15281_changed_15292, ___active_15277_nnz_15284_changed_15294, ___active_15277_stored_15285_changed_15296, ___active_15277_to_sparse_15283_changed_15298, ___active_15277_use_dense_15282_changed_15300, __D_prev_15276_changed_15303, __active_15277_changed_15306, _D_changed_15309, _D_new_changed_15312, __active_15277_in_alt_15286
    glam_args = (G, source, )
    _init_arg_15274 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _init_arg_15274, G, source, ) = kernel_0c56c53f8c7d425281a9c4ec4798fcdb(G, __active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, source, _init_arg_15274)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15274[]))), Int(_init_arg_15274[])))
    _init_arg_15274 = glam_release!(_init_arg_15274, glam_args)
    _changed_15333 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _changed_15333, D, G, ) = kernel_a9c90d5beefc43b2bfb9e91b0530310a(D, source, __active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, G, _changed_15333)
    while _changed_15333[]
        _changed_15333 = glam_release!(_changed_15333, glam_args)
        _D_prev_15276 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_15278 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_prev_15276, _init_arg_15278, D, G, ) = kernel_81232c50fb8844eea6c9bdd1a21744ae(D, __active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, G, _D_prev_15276, _init_arg_15278, finch_size(D, 0))
        _active_15277 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15278[]))), Int(_init_arg_15278[])))
        _init_arg_15278 = glam_release!(_init_arg_15278, glam_args)
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_15280 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_prev_15276, _init_arg_15280, D, G, ) = kernel_c3f0d347dbf540cd99a509291573ca7d(D, G, _active_15277, __active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_prev_15276, D_new, _init_arg_15280, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        _active_15277 = glam_release!(_active_15277, glam_args)
        D_new = glam_release!(D_new, glam_args)
        __active_15277_alt_15279 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15280[]))), Int(_init_arg_15280[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_15280[])), Finch.PlusOneVector(Int64[])))
        _init_arg_15280 = glam_release!(_init_arg_15280, glam_args)
        __active_15277_in_dense_15281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _changed_15313 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_15277_alt_15279, __active_15277_in_dense_15281, __active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_prev_15276, _changed_15313, D, G, ) = kernel_95e6a33e96de4d6f91374574f7bc8596(__active_15277_alt_15279, __active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_prev_15276, D, G, __active_15277_in_dense_15281, _changed_15313)
        while _changed_15313[]
            _changed_15313 = glam_release!(_changed_15313, glam_args)
            _active_15277 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_15276, 0), ))
            D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_15276, 0), ))
            _changed_15287 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_15277_alt_15279, __active_15277_in_dense_15281, __active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_prev_15276, _active_15277, _changed_15287, D, D_new, G, ) = kernel_eb985905c8b844a5a2cc99af4bbac518(_D_prev_15276, D, G, __active_15277_alt_15279, __active_15277_in_dense_15281, __active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _active_15277, D_new, _changed_15287, finch_size(_D_prev_15276, 0), finch_size(G, 1), finch_size(_active_15277, 0), finch_size(D_new, 0))
            while _changed_15287[]
                _changed_15287 = glam_release!(_changed_15287, glam_args)
                ___active_15277_alt_15279_prev_15288 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__active_15277_alt_15279, 0), ))
                ___active_15277_in_dense_15281_prev_15291 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_15277_nnz_15284_prev_15293 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                ___active_15277_stored_15285_prev_15295 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                ___active_15277_to_sparse_15283_prev_15297 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_15277_use_dense_15282_prev_15299 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __D_prev_15276_prev_15301 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_15276, 0), ))
                __active_15277_prev_15304 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_15277, 0), ))
                _D_prev_15307 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
                _D_new_prev_15310 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D_new, 0), ))
                (___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_alt_15279, __active_15277_in_dense_15281, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_stored_15285, __active_15277_to_sparse_15283, _D_new_prev_15310, _D_prev_15276, _D_prev_15307, _active_15277, D, G, ) = kernel_deae33823a774ec58cbde79056194c8a(__active_15277_alt_15279, __active_15277_in_dense_15281, __active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_prev_15276, _active_15277, D, D_new, G, ___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_prev_15304, _D_prev_15307, _D_new_prev_15310, finch_size(__active_15277_alt_15279, 0), finch_size(_D_prev_15276, 0), finch_size(_active_15277, 0), finch_size(D, 0), finch_size(D_new, 0))
                D_new = glam_release!(D_new, glam_args)
                if __active_15277_in_dense_15281[]
                    __active_15277_in_dense_15281 = glam_release!(__active_15277_in_dense_15281, glam_args)
                    _active_15277 = glam_release!(_active_15277, glam_args)
                    _active_15277 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_15276, 0), ))
                    __active_15277_nnz_15284 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_15277_use_dense_15282 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_15277_to_sparse_15283 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_alt_15279, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_new_prev_15310, _D_prev_15276, _D_prev_15307, _active_15277, D, G, ) = kernel_06f8943a0a824a199b7158c91da3c6aa(_D_prev_15276, D, ___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_alt_15279, __active_15277_prev_15304, __active_15277_stored_15285, _D_new_prev_15310, _D_prev_15307, G, _active_15277, __active_15277_nnz_15284, __active_15277_use_dense_15282, __active_15277_to_sparse_15283, finch_size(_D_prev_15276, 0), finch_size(_active_15277, 0))
                    if __active_15277_to_sparse_15283[]
                        __active_15277_alt_15279 = glam_release!(__active_15277_alt_15279, glam_args)
                        __active_15277_alt_15279 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_active_15277, 0), ))
                        (___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_alt_15279, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_new_prev_15310, _D_prev_15276, _D_prev_15307, _active_15277, D, G, ) = kernel_c510c9d2fe4a4ec8b1d947c5a8784d03(_active_15277, ___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_new_prev_15310, _D_prev_15276, _D_prev_15307, D, G, __active_15277_alt_15279, finch_size(_active_15277, 0))
                    end
                else
                    __active_15277_in_dense_15281 = glam_release!(__active_15277_in_dense_15281, glam_args)
                    __active_15277_alt_15279 = glam_release!(__active_15277_alt_15279, glam_args)
                    __active_15277_alt_15279 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_15276, 0), ))
                    (___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_alt_15279, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_to_sparse_15283, _D_new_prev_15310, _D_prev_15276, _D_prev_15307, _active_15277, D, G, ) = kernel_e368b1d1c54f440581ca71a8a78f1370(_D_prev_15276, D, ___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_to_sparse_15283, _D_new_prev_15310, _D_prev_15307, _active_15277, G, __active_15277_alt_15279, finch_size(_D_prev_15276, 0))
                    __active_15277_stored_15285 = glam_dimension_size(__active_15277_alt_15279, 0)
                    __active_15277_use_dense_15282 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_alt_15279, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_new_prev_15310, _D_prev_15276, _D_prev_15307, _active_15277, D, G, ) = kernel_86a10aa36bc046efa0b952626cd045c2(__active_15277_stored_15285, __active_15277_alt_15279, ___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_to_sparse_15283, _D_new_prev_15310, _D_prev_15276, _D_prev_15307, _active_15277, D, G, __active_15277_use_dense_15282)
                    if __active_15277_use_dense_15282[]
                        _active_15277 = glam_release!(_active_15277, glam_args)
                        _active_15277 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__active_15277_alt_15279, 0), ))
                        (___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_alt_15279, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_new_prev_15310, _D_prev_15276, _D_prev_15307, _active_15277, D, G, ) = kernel_b10374f6734f4a3cad268704c52a41bb(__active_15277_alt_15279, ___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_new_prev_15310, _D_prev_15276, _D_prev_15307, D, G, _active_15277, finch_size(__active_15277_alt_15279, 0))
                    end
                end
                __active_15277_in_dense_15281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_alt_15279, __active_15277_in_dense_15281, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_new_prev_15310, _D_prev_15276, _D_prev_15307, _active_15277, D, G, ) = kernel_8ef6c133798b46cda4464e6eb615d779(__active_15277_use_dense_15282, ___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_alt_15279, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_stored_15285, __active_15277_to_sparse_15283, _D_new_prev_15310, _D_prev_15276, _D_prev_15307, _active_15277, D, G, __active_15277_in_dense_15281)
                if __active_15277_use_dense_15282[]
                    D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                    (___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_alt_15279, __active_15277_in_dense_15281, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_new_prev_15310, _D_prev_15276, _D_prev_15307, _active_15277, D, D_new, G, ) = kernel_690a6e1fa4e0496e99de1caee26b1bbe(_active_15277, D, _D_prev_15276, G, ___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_alt_15279, __active_15277_in_dense_15281, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_new_prev_15310, _D_prev_15307, D_new, finch_size(_active_15277, 0), finch_size(G, 1))
                else
                    D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                    (___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_alt_15279, __active_15277_in_dense_15281, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_new_prev_15310, _D_prev_15276, _D_prev_15307, _active_15277, D, D_new, G, ) = kernel_e7dd6bdcf6b7457a8127146bb9f023d4(__active_15277_alt_15279, D, _D_prev_15276, G, ___active_15277_alt_15279_prev_15288, ___active_15277_in_dense_15281_prev_15291, ___active_15277_nnz_15284_prev_15293, ___active_15277_stored_15285_prev_15295, ___active_15277_to_sparse_15283_prev_15297, ___active_15277_use_dense_15282_prev_15299, __D_prev_15276_prev_15301, __active_15277_in_dense_15281, __active_15277_nnz_15284, __active_15277_prev_15304, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_new_prev_15310, _D_prev_15307, _active_15277, D_new, finch_size(__active_15277_alt_15279, 0), finch_size(G, 1))
                end
                ___active_15277_alt_15279_changed_15290 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_15277_in_dense_15281_changed_15292 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_15277_nnz_15284_changed_15294 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_15277_stored_15285_changed_15296 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_15277_to_sparse_15283_changed_15298 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_15277_use_dense_15282_changed_15300 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __D_prev_15276_changed_15303 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_15277_changed_15306 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_changed_15309 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_new_changed_15312 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _changed_15287 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_15277_alt_15279, __active_15277_in_dense_15281, __active_15277_nnz_15284, __active_15277_stored_15285, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_prev_15276, _active_15277, _changed_15287, D, D_new, G, ) = kernel_85ff132a9b3e4842b8fd378d558c3eac(D, D_new, __active_15277_alt_15279, ___active_15277_alt_15279_prev_15288, __active_15277_in_dense_15281, ___active_15277_in_dense_15281_prev_15291, __active_15277_nnz_15284, ___active_15277_nnz_15284_prev_15293, __active_15277_stored_15285, ___active_15277_stored_15285_prev_15295, __active_15277_to_sparse_15283, ___active_15277_to_sparse_15283_prev_15297, __active_15277_use_dense_15282, ___active_15277_use_dense_15282_prev_15299, _D_prev_15276, __D_prev_15276_prev_15301, _active_15277, __active_15277_prev_15304, _D_prev_15307, _D_new_prev_15310, G, ___active_15277_alt_15279_changed_15290, ___active_15277_in_dense_15281_changed_15292, ___active_15277_nnz_15284_changed_15294, ___active_15277_stored_15285_changed_15296, ___active_15277_to_sparse_15283_changed_15298, ___active_15277_use_dense_15282_changed_15300, __D_prev_15276_changed_15303, __active_15277_changed_15306, _D_changed_15309, _D_new_changed_15312, _changed_15287, finch_size(D, 0), finch_size(D_new, 0), finch_size(__active_15277_alt_15279, 0), finch_size(_D_prev_15276, 0), finch_size(_active_15277, 0))
                ___active_15277_alt_15279_changed_15290 = glam_release!(___active_15277_alt_15279_changed_15290, glam_args)
                ___active_15277_alt_15279_prev_15288 = glam_release!(___active_15277_alt_15279_prev_15288, glam_args)
                ___active_15277_in_dense_15281_changed_15292 = glam_release!(___active_15277_in_dense_15281_changed_15292, glam_args)
                ___active_15277_in_dense_15281_prev_15291 = glam_release!(___active_15277_in_dense_15281_prev_15291, glam_args)
                ___active_15277_nnz_15284_changed_15294 = glam_release!(___active_15277_nnz_15284_changed_15294, glam_args)
                ___active_15277_nnz_15284_prev_15293 = glam_release!(___active_15277_nnz_15284_prev_15293, glam_args)
                ___active_15277_stored_15285_changed_15296 = glam_release!(___active_15277_stored_15285_changed_15296, glam_args)
                ___active_15277_stored_15285_prev_15295 = glam_release!(___active_15277_stored_15285_prev_15295, glam_args)
                ___active_15277_to_sparse_15283_changed_15298 = glam_release!(___active_15277_to_sparse_15283_changed_15298, glam_args)
                ___active_15277_to_sparse_15283_prev_15297 = glam_release!(___active_15277_to_sparse_15283_prev_15297, glam_args)
                ___active_15277_use_dense_15282_changed_15300 = glam_release!(___active_15277_use_dense_15282_changed_15300, glam_args)
                ___active_15277_use_dense_15282_prev_15299 = glam_release!(___active_15277_use_dense_15282_prev_15299, glam_args)
                __D_prev_15276_changed_15303 = glam_release!(__D_prev_15276_changed_15303, glam_args)
                __D_prev_15276_prev_15301 = glam_release!(__D_prev_15276_prev_15301, glam_args)
                __active_15277_changed_15306 = glam_release!(__active_15277_changed_15306, glam_args)
                __active_15277_prev_15304 = glam_release!(__active_15277_prev_15304, glam_args)
                _D_changed_15309 = glam_release!(_D_changed_15309, glam_args)
                _D_new_changed_15312 = glam_release!(_D_new_changed_15312, glam_args)
                _D_new_prev_15310 = glam_release!(_D_new_prev_15310, glam_args)
                _D_prev_15307 = glam_release!(_D_prev_15307, glam_args)
            end
            _changed_15287 = glam_release!(_changed_15287, glam_args)
            break
        end
        _changed_15313 = glam_release!(_changed_15313, glam_args)
        __active_15277_in_alt_15286 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_15277_in_alt_15286, D, ) = kernel_6fb38a019e624b3fb6519d148a429eea(__active_15277_in_dense_15281, D, __active_15277_in_alt_15286)
        __active_15277_alt_15279 = glam_release!(__active_15277_alt_15279, glam_args)
        __active_15277_in_dense_15281 = glam_release!(__active_15277_in_dense_15281, glam_args)
        _D_prev_15276 = glam_release!(_D_prev_15276, glam_args)
        _active_15277 = glam_release!(_active_15277, glam_args)
        D_new = glam_release!(D_new, glam_args)
        if __active_15277_in_alt_15286[]
            __active_15277_in_alt_15286 = glam_release!(__active_15277_in_alt_15286, glam_args)
        else
            __active_15277_in_alt_15286 = glam_release!(__active_15277_in_alt_15286, glam_args)
        end
        break
    end
    _changed_15333 = glam_release!(_changed_15333, glam_args)
    return (D, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = sssp(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
