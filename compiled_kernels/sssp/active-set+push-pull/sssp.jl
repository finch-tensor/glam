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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19622 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#19622, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_f712bec0009e4f94b21c5aa714e3641d(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19662 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#19662, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_020e122a35bb444ba101d291422dfc0b(v0,v1,v2,v3)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= true
        return v3,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#19626 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#19624, #init_arg#19626, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = 1
    Finch.@finch_kernel function kernel_f685a3a5cc0e4953bf50071f86f40486(v0,v1,v2,v3,v4)
        v2 .= Inf
        for v8 = 1:v4
            v2[v8] <<Finch.initwrite(Inf)>>= v0[v8]
        end
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v3,v0,v1
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#19628 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#19624, #init_arg#19628, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = 1
        v8 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_c2cf799502e84957aca8c150ec587e46(v0,v1,v2,v3,v4,v5,v6,v8,v11)
        v4 .= Inf
        for v12 = 1:v6
            if !isequal(v0[v12],Inf)
                for v13 = 1:v8
                    v4[v13] <<min>>= (v0[v12] + v1[v13,v12])
                end
            end
        end
        for v14 = 1:v11
            v0[v14] <<min>>= v4[v14]
        end
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v3,v5,v0,v1
    end
end)

# block kernel 4
# arguments: ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19625_in_dense#19629 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#19655 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19625_alt#19627, ##active#19625_in_dense#19629, #D_prev#19624, #changed#19655, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_779b713ca7bf4e7c843db8b3dcbe0155(v0,v1,v2,v3,v4,v5)
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= true
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 5
# arguments: #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#19625_in_dense#19629 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#19625_alt#19627, ##active#19625_in_dense#19629, #D_prev#19624, #active#19625, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
        v10 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_04b001936e6a4927b7ee894cb1889c1e(v0,v1,v2,v3,v4,v5,v6,v7,v10,v12,v13)
        v5 .= Inf
        for v14 = 1:v7
            v5[v14] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v14],v1[v14]),v1[v14],Inf)
        end
        for v15 = 1:v12
            if !isequal(v5[v15],Inf)
                v0[v15] := v1[v15]
            end
        end
        v6 .= Inf
        for v16 = 1:v12
            if !isequal(v5[v16],Inf)
                for v17 = 1:v10
                    v6[v17] <<min>>= (v5[v16] + v2[v17,v16])
                end
            end
        end
        for v18 = 1:v13
            v1[v18] <<min>>= v6[v18]
        end
        return v3,v4,v0,v5,v1,v2
    end
end)

# block kernel 6
# arguments: ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#19625_in_dense#19629 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19648 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_in_dense#19629, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, #changed#19648, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_70dc9eb346be464498b6e2e8d9c8d401(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 7
# arguments: #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#19625_in_dense#19629 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#19624_prev#19649, ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_in_dense#19629, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = 1
    Finch.@finch_kernel function kernel_402df46c5ebc42c6811a197004fd60f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v20 = 1:v11
            v10[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        return v10,v1,v2,v3,v4,v0,v5,v6,v7,v8,v9
    end
end)

# block kernel 8
# arguments: #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#19625_nnz#19632 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19625_use_dense#19630 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19625_to_sparse#19631 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#19624_prev#19649, ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_to_sparse#19631, ##active#19625_use_dense#19630, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_b5f4805f5f024d998a77c1cbc7d89167(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v21)
        v9 .= Inf
        for v22 = 1:v13
            v9[v22] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v22],v1[v22]),v1[v22],Inf)
        end
        v10 .= 0
        for v23 = 1:v21
            v10[] += !isequal(v9[v23],Inf)
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > (0.1 * finch_size(v9,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v3,v4,v5,v12,v11,v0,v6,v7,v9,v1,v8
    end
end)

# block kernel 9
# arguments: #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_use_dense#19630 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#19624_prev#19649, ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_use_dense#19630, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_2a15ef63b8224f58bf98e4ea91a36c41(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v20 = 1:v11
            if !isequal(v0[v20],Inf)
                v10[v20] <<Finch.initwrite(Inf)>>= v0[v20]
            end
        end
        return v1,v2,v3,v10,v4,v5,v6,v7,v0,v8,v9
    end
end)

# block kernel 10
# arguments: #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#19624_prev#19649, ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
    Finch.@finch_kernel function kernel_86291c62ee91428eb64d72c74854f755(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= Inf
        for v19 = 1:v10
            if !isequal(ifelse(!isequal(v0[v19],v1[v19]),v1[v19],Inf),Inf)
                v9[v19] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v19],v1[v19]),v1[v19],Inf)
            end
        end
        return v2,v3,v4,v9,v0,v5,v6,v7,v1,v8
    end
end)

# block kernel 11
# arguments: ##active#19625_stored#19633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19625_use_dense#19630 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#19624_prev#19649, ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_use_dense#19630, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3e52dc77b9a0412a89a79431ad142558(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v1,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 12
# arguments: ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_use_dense#19630 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#19624_prev#19649, ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_use_dense#19630, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = 1
    Finch.@finch_kernel function kernel_e8c81ab8067741e881830726e1b381f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v20 = 1:v11
            v10[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 13
# arguments: ##active#19625_use_dense#19630 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19625_in_dense#19629 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#19624_prev#19649, ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_in_dense#19629, ##active#19625_use_dense#19630, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e30a45003f724420a8361ab844ba3bb1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v11,v0,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 14
# arguments: #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#19625_in_dense#19629 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#19638 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#19639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#19640 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#19624_prev#19649, ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_in_dense#19629, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, #push_pull_condition#19640, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
    Finch.@finch_kernel function kernel_8f3f93e5aadf4f9c8bda27c5ab9fd1dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v23 = 1:v14
            if !isequal(v0[v23],Inf)
                v2[v23] := v1[v23]
            end
        end
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (max(finch_size(v3,0),1) * max(min(finch_size(v0,0),v4[]),1))
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v5,0)),1) * max(v6[],1))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v11[] <= v12[])
        return v7,v4,v8,v9,v10,v2,v3,v6,v0,v13,v1,v5
    end
end)

# block kernel 15
# arguments: #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#19625_in_dense#19629 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#20140 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#19624_prev#19649, ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_in_dense#19629, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_82d62e985d74407ab5bd8d021b3e8594(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v23 = 1:v14
            v12 .= Inf
            for v24 = 1:v13
                v12[] <<min>>= (v0[v24] + v1[v24,v23])
            end
            v11[v23] <<min>>= v12[]
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v0,v9,v11,v10
    end
end)

# block kernel 16
# arguments: #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#19625_in_dense#19629 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#19624_prev#19649, ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_in_dense#19629, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_b372cbfb938c4a02a6503152958f6462(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= Inf
        for v22 = 1:v12
            if !isequal(v0[v22],Inf)
                for v23 = 1:v14
                    v11[v23] <<min>>= (v0[v22] + v1[v23,v22])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v1
    end
end)

# block kernel 17
# arguments: ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_in_dense#19629 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#19624_prev#19649, ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_in_dense#19629, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
    Finch.@finch_kernel function kernel_fb4a98fe92ef497a9df5c831e3225dc8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v20 = 1:v11
            if !isequal(v0[v20],Inf)
                v2[v20] := v1[v20]
            end
        end
        return v3,v4,v5,v0,v6,v2,v7,v8,v9,v1,v10
    end
end)

# block kernel 18
# arguments: #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#19625_alt#19627_stored#19642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#19625_in_dense#19629 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#19646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#19647 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#19624_prev#19649, ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_in_dense#19629, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, #push_pull_condition#19647, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8e6dca0a8bc24065889180a0ce674c36(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v5,v6,v2,v7,v8,v9,v0,v4,v10,v14,v11,v3
    end
end)

# block kernel 19
# arguments: ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_in_dense#19629 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#20254 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#19624_prev#19649, ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_in_dense#19629, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_719ce2c814ca4eddb973e2fc30e17c6e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v23 = 1:v14
            v12 .= Inf
            for v24 = 1:v13
                v12[] <<min>>= (v0[Finch.follow(v24)] + v1[v24,v23])
            end
            v11[v23] <<min>>= v12[]
        end
        return v2,v3,v4,v0,v5,v6,v1,v7,v8,v9,v11,v10
    end
end)

# block kernel 20
# arguments: ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_in_dense#19629 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#19624_prev#19649, ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_in_dense#19629, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_b949add62ff047459a02bf570dcf9c54(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= Inf
        for v22 = 1:v12
            if !isequal(v0[v22],Inf)
                for v23 = 1:v14
                    v11[v23] <<min>>= (v0[v22] + v1[v23,v22])
                end
            end
        end
        return v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v1
    end
end)

# block kernel 21
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#19624 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#19624_prev#19649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#19635_stored#19636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#19641_stored#19643 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19625_alt#19627 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#19625_in_dense#19629 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19625 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#19624_changed#19651 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#19654 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#19648 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#19635_stored#19636, ##G_T#19641_stored#19643, ##active#19625_alt#19627, ##active#19625_in_dense#19629, #D_prev#19624, #G_T#19635, #G_stored#19637, #active#19625, #changed#19648, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_2f5afef2e8fe4bf385ea2628f8e7bc57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v25 = 1:v16
            v0[v25] <<min>>= v1[v25]
        end
        v12 .= false
        for v26 = 1:v17
            v12[] |= !isequal(v2[v26],v3[v26])
        end
        v13 .= false
        for v27 = 1:v15
            v13[] |= !isequal(v0[v27],v2[v27])
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= Finch.or(v12[],v13[])
        return v4,v5,v6,v7,v2,v8,v9,v10,v14,v0,v11
    end
end)

# block kernel 22
# arguments: ##active#19625_in_dense#19629 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#19625_in_alt#19634 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19625_in_alt#19634, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e2204e7a2ef14c6e9dcf54376976d3f8(v0,v1,v2)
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
    local _init_arg_19622, D, _changed_19662, _D_prev_19624, _init_arg_19626, _active_19625, D_new, _init_arg_19628, __active_19625_alt_19627, __active_19625_in_dense_19629, _changed_19655, _G_T_19635, _G_stored_19637, __G_T_19635_stored_19636, __G_T_19641_stored_19643, _changed_19648, __D_prev_19624_prev_19649, __active_19625_nnz_19632, __active_19625_use_dense_19630, __active_19625_to_sparse_19631, __active_19625_stored_19633, _push_pull_cost_19638, _push_pull_cost_19639, _push_pull_condition_19640, _short_circuit_20140, ___active_19625_alt_19627_stored_19642, _push_pull_cost_19645, _push_pull_cost_19646, _push_pull_condition_19647, _short_circuit_20254, __D_prev_19624_changed_19651, _D_changed_19654, __active_19625_in_alt_19634
    glam_args = (G, source, )
    _init_arg_19622 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_19622, G, source, ) = kernel_f712bec0009e4f94b21c5aa714e3641d(G, source, _init_arg_19622)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19622[]))), Int(_init_arg_19622[])))
    _init_arg_19622 = glam_release!(_init_arg_19622, glam_args)
    _changed_19662 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_19662, D, G, ) = kernel_020e122a35bb444ba101d291422dfc0b(D, source, G, _changed_19662)
    while _changed_19662[]
        _changed_19662 = glam_release!(_changed_19662, glam_args)
        _D_prev_19624 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_19626 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_19624, _init_arg_19626, D, G, ) = kernel_f685a3a5cc0e4953bf50071f86f40486(D, G, _D_prev_19624, _init_arg_19626, finch_size(D, 0))
        _active_19625 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19626[]))), Int(_init_arg_19626[])))
        _init_arg_19626 = glam_release!(_init_arg_19626, glam_args)
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_19628 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_19624, _init_arg_19628, D, G, ) = kernel_c2cf799502e84957aca8c150ec587e46(D, G, _active_19625, _D_prev_19624, D_new, _init_arg_19628, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        _active_19625 = glam_release!(_active_19625, glam_args)
        D_new = glam_release!(D_new, glam_args)
        __active_19625_alt_19627 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19628[]))), Int(_init_arg_19628[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_19628[])), Finch.PlusOneVector(Int64[])))
        _init_arg_19628 = glam_release!(_init_arg_19628, glam_args)
        __active_19625_in_dense_19629 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _changed_19655 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _changed_19655, D, G, ) = kernel_779b713ca7bf4e7c843db8b3dcbe0155(__active_19625_alt_19627, _D_prev_19624, D, G, __active_19625_in_dense_19629, _changed_19655)
        while _changed_19655[]
            _changed_19655 = glam_release!(_changed_19655, glam_args)
            _active_19625 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_19624, 0), ))
            D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_19624, 0), ))
            (__active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _active_19625, D, G, ) = kernel_04b001936e6a4927b7ee894cb1889c1e(_D_prev_19624, D, G, __active_19625_alt_19627, __active_19625_in_dense_19629, _active_19625, D_new, finch_size(_D_prev_19624, 0), finch_size(G, 1), finch_size(_active_19625, 0), finch_size(D_new, 0))
            D_new = glam_release!(D_new, glam_args)
            _G_T_19635 = glam_transpose(G, (1, 0,))
            _G_stored_19637 = glam_dimension_size(G, 1)
            __G_T_19635_stored_19636 = glam_dimension_size(_G_T_19635, 1)
            __G_T_19641_stored_19643 = glam_dimension_size(_G_T_19635, 1)
            _changed_19648 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, _changed_19648, D, G, ) = kernel_70dc9eb346be464498b6e2e8d9c8d401(__G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, G, _changed_19648)
            while _changed_19648[]
                _changed_19648 = glam_release!(_changed_19648, glam_args)
                __D_prev_19624_prev_19649 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_19624, 0), ))
                (__D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, G, ) = kernel_402df46c5ebc42c6811a197004fd60f2(_D_prev_19624, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _G_T_19635, _G_stored_19637, _active_19625, D, G, __D_prev_19624_prev_19649, finch_size(_D_prev_19624, 0))
                if __active_19625_in_dense_19629[]
                    __active_19625_in_dense_19629 = glam_release!(__active_19625_in_dense_19629, glam_args)
                    _active_19625 = glam_release!(_active_19625, glam_args)
                    _active_19625 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_19624, 0), ))
                    __active_19625_nnz_19632 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_19625_use_dense_19630 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_19625_to_sparse_19631 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_to_sparse_19631, __active_19625_use_dense_19630, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, G, ) = kernel_b5f4805f5f024d998a77c1cbc7d89167(_D_prev_19624, D, __D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, _G_T_19635, _G_stored_19637, G, _active_19625, __active_19625_nnz_19632, __active_19625_use_dense_19630, __active_19625_to_sparse_19631, finch_size(_D_prev_19624, 0), finch_size(_active_19625, 0))
                    __active_19625_nnz_19632 = glam_release!(__active_19625_nnz_19632, glam_args)
                    if __active_19625_to_sparse_19631[]
                        __active_19625_to_sparse_19631 = glam_release!(__active_19625_to_sparse_19631, glam_args)
                        __active_19625_alt_19627 = glam_release!(__active_19625_alt_19627, glam_args)
                        __active_19625_alt_19627 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_active_19625, 0), ))
                        (__D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_use_dense_19630, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, G, ) = kernel_2a15ef63b8224f58bf98e4ea91a36c41(_active_19625, __D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_use_dense_19630, _D_prev_19624, _G_T_19635, _G_stored_19637, D, G, __active_19625_alt_19627, finch_size(_active_19625, 0))
                    else
                        __active_19625_to_sparse_19631 = glam_release!(__active_19625_to_sparse_19631, glam_args)
                    end
                else
                    __active_19625_in_dense_19629 = glam_release!(__active_19625_in_dense_19629, glam_args)
                    __active_19625_alt_19627 = glam_release!(__active_19625_alt_19627, glam_args)
                    __active_19625_alt_19627 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_19624, 0), ))
                    (__D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, G, ) = kernel_86291c62ee91428eb64d72c74854f755(_D_prev_19624, D, __D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, _G_T_19635, _G_stored_19637, _active_19625, G, __active_19625_alt_19627, finch_size(_D_prev_19624, 0))
                    __active_19625_stored_19633 = glam_dimension_size(__active_19625_alt_19627, 0)
                    __active_19625_use_dense_19630 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_use_dense_19630, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, G, ) = kernel_3e52dc77b9a0412a89a79431ad142558(__active_19625_stored_19633, __active_19625_alt_19627, __D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, G, __active_19625_use_dense_19630)
                    __active_19625_stored_19633 = glam_release!(__active_19625_stored_19633, glam_args)
                    if __active_19625_use_dense_19630[]
                        _active_19625 = glam_release!(_active_19625, glam_args)
                        _active_19625 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__active_19625_alt_19627, 0), ))
                        (__D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_use_dense_19630, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, G, ) = kernel_e8c81ab8067741e881830726e1b381f0(__active_19625_alt_19627, __D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_use_dense_19630, _D_prev_19624, _G_T_19635, _G_stored_19637, D, G, _active_19625, finch_size(__active_19625_alt_19627, 0))
                    end
                end
                __active_19625_in_dense_19629 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, __active_19625_use_dense_19630, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, G, ) = kernel_e30a45003f724420a8361ab844ba3bb1(__active_19625_use_dense_19630, __D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, G, __active_19625_in_dense_19629)
                if __active_19625_use_dense_19630[]
                    __active_19625_use_dense_19630 = glam_release!(__active_19625_use_dense_19630, glam_args)
                    _push_pull_cost_19638 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_19639 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_condition_19640 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, _push_pull_condition_19640, D, G, ) = kernel_8f3f93e5aadf4f9c8bda27c5ab9fd1dc(_active_19625, D, _D_prev_19624, _G_T_19635, __G_T_19635_stored_19636, G, _G_stored_19637, __D_prev_19624_prev_19649, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _push_pull_cost_19638, _push_pull_cost_19639, _push_pull_condition_19640, finch_size(_active_19625, 0))
                    _push_pull_cost_19638 = glam_release!(_push_pull_cost_19638, glam_args)
                    _push_pull_cost_19639 = glam_release!(_push_pull_cost_19639, glam_args)
                    if _push_pull_condition_19640[]
                        _push_pull_condition_19640 = glam_release!(_push_pull_condition_19640, glam_args)
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_19635, 0), ))
                        _short_circuit_20140 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, D_new, G, ) = kernel_82d62e985d74407ab5bd8d021b3e8594(_active_19625, _G_T_19635, __D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _G_stored_19637, D, G, D_new, _short_circuit_20140, finch_size(_active_19625, 0), finch_size(_G_T_19635, 0))
                        _short_circuit_20140 = glam_release!(_short_circuit_20140, glam_args)
                    else
                        _push_pull_condition_19640 = glam_release!(_push_pull_condition_19640, glam_args)
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (__D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, D_new, G, ) = kernel_b372cbfb938c4a02a6503152958f6462(_active_19625, G, __D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _G_T_19635, _G_stored_19637, D, D_new, finch_size(_active_19625, 0), finch_size(G, 1))
                    end
                else
                    __active_19625_use_dense_19630 = glam_release!(__active_19625_use_dense_19630, glam_args)
                    (__D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, G, ) = kernel_fb4a98fe92ef497a9df5c831e3225dc8(__active_19625_alt_19627, D, _D_prev_19624, __D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_in_dense_19629, _G_T_19635, _G_stored_19637, _active_19625, G, finch_size(__active_19625_alt_19627, 0))
                    ___active_19625_alt_19627_stored_19642 = glam_dimension_size(__active_19625_alt_19627, 0)
                    _push_pull_cost_19645 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_19646 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_condition_19647 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, _push_pull_condition_19647, D, G, ) = kernel_8e6dca0a8bc24065889180a0ce674c36(_G_T_19635, ___active_19625_alt_19627_stored_19642, __G_T_19641_stored_19643, G, _G_stored_19637, __D_prev_19624_prev_19649, __G_T_19635_stored_19636, __active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _active_19625, D, _push_pull_cost_19645, _push_pull_cost_19646, _push_pull_condition_19647)
                    ___active_19625_alt_19627_stored_19642 = glam_release!(___active_19625_alt_19627_stored_19642, glam_args)
                    _push_pull_cost_19645 = glam_release!(_push_pull_cost_19645, glam_args)
                    _push_pull_cost_19646 = glam_release!(_push_pull_cost_19646, glam_args)
                    if _push_pull_condition_19647[]
                        _push_pull_condition_19647 = glam_release!(_push_pull_condition_19647, glam_args)
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_19635, 0), ))
                        _short_circuit_20254 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, D_new, G, ) = kernel_719ce2c814ca4eddb973e2fc30e17c6e(__active_19625_alt_19627, _G_T_19635, __D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_in_dense_19629, _D_prev_19624, _G_stored_19637, _active_19625, D, G, D_new, _short_circuit_20254, finch_size(__active_19625_alt_19627, 0), finch_size(_G_T_19635, 0))
                        _short_circuit_20254 = glam_release!(_short_circuit_20254, glam_args)
                    else
                        _push_pull_condition_19647 = glam_release!(_push_pull_condition_19647, glam_args)
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (__D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, D_new, G, ) = kernel_b949add62ff047459a02bf570dcf9c54(__active_19625_alt_19627, G, __D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_in_dense_19629, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, D, D_new, finch_size(__active_19625_alt_19627, 0), finch_size(G, 1))
                    end
                end
                __D_prev_19624_changed_19651 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_changed_19654 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _changed_19648 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _D_prev_19624, _G_T_19635, _G_stored_19637, _active_19625, _changed_19648, D, G, ) = kernel_2f5afef2e8fe4bf385ea2628f8e7bc57(D, D_new, _D_prev_19624, __D_prev_19624_prev_19649, __G_T_19635_stored_19636, __G_T_19641_stored_19643, __active_19625_alt_19627, __active_19625_in_dense_19629, _G_T_19635, _G_stored_19637, _active_19625, G, __D_prev_19624_changed_19651, _D_changed_19654, _changed_19648, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_19624, 0))
                __D_prev_19624_changed_19651 = glam_release!(__D_prev_19624_changed_19651, glam_args)
                __D_prev_19624_prev_19649 = glam_release!(__D_prev_19624_prev_19649, glam_args)
                _D_changed_19654 = glam_release!(_D_changed_19654, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_19648 = glam_release!(_changed_19648, glam_args)
            break
        end
        _changed_19655 = glam_release!(_changed_19655, glam_args)
        __active_19625_in_alt_19634 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_19625_in_alt_19634, D, ) = kernel_e2204e7a2ef14c6e9dcf54376976d3f8(__active_19625_in_dense_19629, D, __active_19625_in_alt_19634)
        __active_19625_alt_19627 = glam_release!(__active_19625_alt_19627, glam_args)
        __active_19625_in_dense_19629 = glam_release!(__active_19625_in_dense_19629, glam_args)
        _D_prev_19624 = glam_release!(_D_prev_19624, glam_args)
        _active_19625 = glam_release!(_active_19625, glam_args)
        if __active_19625_in_alt_19634[]
            __active_19625_in_alt_19634 = glam_release!(__active_19625_in_alt_19634, glam_args)
        else
            __active_19625_in_alt_19634 = glam_release!(__active_19625_in_alt_19634, glam_args)
        end
        break
    end
    _changed_19662 = glam_release!(_changed_19662, glam_args)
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
