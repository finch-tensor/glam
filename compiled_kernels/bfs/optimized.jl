module Glam_bfs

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#468 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#468, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_e5f045c36c0b45e388cf3bf65fb1b377(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#469 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#469, G, frontier
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_a98b7f4b41da4ce2a633139b602e8763(v0,v1,v2,v3)
        v0[identity(v1[] + 1)] := true
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v3,v2,v0
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_dca752b929af488f9546f5b49692cdd2(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= 1
        return v0,v1,v3,v2
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #init_arg#479 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#480 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#479, #init_arg#480, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_5b55c775aea24f05885cfa02a9050dc6(v0,v1,v2,v3,v4,v5)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v4,v5,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #G_T#471 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#471_staged#531 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: #G_T#471, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_a5894ddcbf7e4890bab8fba51bee4b15(v0,v1,v2,v3,v4,v5,v6,v7,v12,v13)
        v5 .= false
        for v14 = 1:v6
            for v15 = 1:v7
                if !isequal(v0[v15,v14],false)
                    v5[v14,v15] <<Finch.initwrite(false)>>= v0[v15,v14]
                end
            end
        end
        v4 .= false
        for v16 = 1:v12
            for v17 = 1:v13
                if !isequal(v5[v17,v16],false)
                    v4[v17,v16] <<Finch.initwrite(false)>>= v5[v17,v16]
                end
            end
        end
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 5
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#471_stored#473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#471 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #init_arg#483 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#471_stored#473, #G_T#471, #G_stored#474, #init_arg#483, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_68e4af5038ce4538aed385e9cc2a2ed3(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v7,v4,v0,v5,v6
    end
end)

# block kernel 6
# arguments: ##G_T#471_stored#473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#471 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #changed#481 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#471_stored#473, #G_T#471, #G_stored#474, #changed#481, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_07796a0b11bd4ddea3f073144d4ccde2(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v7,v3,v4,v5,v6
    end
end)

# block kernel 7
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#471_stored#473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#471 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_prev#482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#471_stored#473, #G_T#471, #G_stored#474, #frontier_prev#482, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = 1
    Finch.@finch_kernel function kernel_ae799eb2ff6544dc97ba682d2877ad17(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= false
        for v15 = 1:v8
            if !isequal(v0[v15],false)
                v7[v15] <<Finch.initwrite(false)>>= v0[v15]
            end
        end
        for v16 = 1:v8
            v1[v16] |= (v0[v16] * v2[])
        end
        return v3,v4,v5,v7,v6,v0,v2,v1
    end
end)

# block kernel 8
# arguments: #G_T#471 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #frontier_stored#472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#471_stored#473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_prev#482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#477 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#471_stored#473, #G_T#471, #G_stored#474, #frontier_prev#482, #push_pull_condition#477, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5d88fc020bd949b5ae8c27574845941d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v5[],finch_size(v1,0)),1))
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v9[] <= v10[])
        return v3,v0,v5,v6,v11,v4,v7,v8,v1
    end
end)

# block kernel 9
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#471 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#471_stored#473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_prev#482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#467 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #short_circuit#656 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#471_stored#473, #G_T#471, #G_stored#474, #frontier#467, #frontier_prev#482, G, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.ShortCircuitScalar{false, Bool}()
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_a9cc25b8aa174882bc39c9de12643293(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v8 .= false
        for v18 = 1:v11
            if isequal(v2[v18],0)
                v9 .= false
                for v19 = 1:v10
                    v9[] |= Finch.and(Finch.and(v0[Finch.follow(v19)],v1[v19,v18]),isequal(v2[v18],0))
                end
                if !isequal(v9[],false)
                    v8[v18] |= v9[]
                end
            end
        end
        return v3,v1,v4,v8,v5,v6,v7,v2
    end
end)

# block kernel 10
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#471_stored#473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#471 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_prev#482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#467 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#471_stored#473, #G_T#471, #G_stored#474, #frontier#467, #frontier_prev#482, G, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_5ef57376830c428888bcfb86c0d0a979(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        v8 .= false
        for v17 = 1:v9
            if !isequal(v0[v17],false)
                for v18 = 1:v11
                    if !isequal(Finch.and(Finch.and(v0[v17],v1[v18,v17]),isequal(v2[v18],0)),false)
                        v8[v18] |= Finch.and(Finch.and(v0[v17],v1[v18,v17]),isequal(v2[v18],0))
                    end
                end
            end
        end
        return v3,v4,v5,v8,v6,v1,v7,v2
    end
end)

# block kernel 11
# arguments: #frontier#467 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_prev#482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#471_stored#473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#471 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), visited :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #changed#481 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#471_stored#473, #G_T#471, #G_stored#474, #changed#481, G, frontier, level_idx, visited
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_47cb78f1369a4ef18af618ddb88fa0ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v17)
        v8 .= false
        for v18 = 1:v10
            if !isequal(v0[v18],false)
                v8[v18] <<Finch.initwrite(false)>>= v0[v18]
            end
        end
        v1[] += 1
        v9 .= false
        for v19 = 1:v17
            v9[] |= !isequal(v8[v19],v2[v19])
        end
        return v3,v4,v5,v9,v6,v8,v1,v7
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1, 1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))

function bfs(G, source)
    local _init_arg_468, frontier, _init_arg_469, visited, level_idx, __G_T_471_found_478, _G_T_471, _init_arg_479, _init_arg_480, __G_T_471_staged_531, _G_stored_474, __G_T_471_stored_473, _init_arg_483, _changed_481, _frontier_prev_482, _frontier_stored_472, _push_pull_cost_475, _push_pull_cost_476, _push_pull_condition_477, _frontier_467, _short_circuit_656
    glam_args = (G, source, )
    _init_arg_468 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_468, G, source, ) = kernel_e5f045c36c0b45e388cf3bf65fb1b377(G, source, _init_arg_468)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_468[]))), Int(_init_arg_468[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_468[])), Finch.PlusOneVector(Int64[])))
    _init_arg_468 = glam_release!(_init_arg_468, glam_args)
    _init_arg_469 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_469, G, frontier, ) = kernel_a98b7f4b41da4ce2a633139b602e8763(frontier, source, G, _init_arg_469)
    visited = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_469[]))), Int(_init_arg_469[])))
    _init_arg_469 = glam_release!(_init_arg_469, glam_args)
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (G, frontier, level_idx, visited, ) = kernel_dca752b929af488f9546f5b49692cdd2(G, frontier, visited, level_idx)
    __G_T_471_found_478 = glam_has_transpose(G, (1, 0,))
    if __G_T_471_found_478[]
        __G_T_471_found_478 = glam_release!(__G_T_471_found_478, glam_args)
        _G_T_471 = glam_transpose(G, (1, 0,))
    else
        __G_T_471_found_478 = glam_release!(__G_T_471_found_478, glam_args)
        _init_arg_479 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_480 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_479, _init_arg_480, G, frontier, level_idx, visited, ) = kernel_5b55c775aea24f05885cfa02a9050dc6(G, frontier, level_idx, visited, _init_arg_479, _init_arg_480)
        _init_arg_479 = glam_release!(_init_arg_479, glam_args)
        _init_arg_480 = glam_release!(_init_arg_480, glam_args)
        _G_T_471 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), finch_size(G, 0), ))
        __G_T_471_staged_531 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), finch_size(G, 0), ))
        (_G_T_471, G, frontier, level_idx, visited, ) = kernel_a5894ddcbf7e4890bab8fba51bee4b15(G, frontier, level_idx, visited, _G_T_471, __G_T_471_staged_531, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_471_staged_531, 0), finch_size(__G_T_471_staged_531, 1))
        __G_T_471_staged_531 = glam_release!(__G_T_471_staged_531, glam_args)
    end
    _G_stored_474 = glam_dimension_size(G, 1)
    __G_T_471_stored_473 = glam_dimension_size(_G_T_471, 1)
    _init_arg_483 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_471_stored_473, _G_T_471, _G_stored_474, _init_arg_483, G, frontier, level_idx, visited, ) = kernel_68e4af5038ce4538aed385e9cc2a2ed3(frontier, __G_T_471_stored_473, _G_T_471, _G_stored_474, G, level_idx, visited, _init_arg_483)
    _init_arg_483 = glam_release!(_init_arg_483, glam_args)
    _changed_481 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (__G_T_471_stored_473, _G_T_471, _G_stored_474, _changed_481, G, frontier, level_idx, visited, ) = kernel_07796a0b11bd4ddea3f073144d4ccde2(__G_T_471_stored_473, _G_T_471, _G_stored_474, G, frontier, level_idx, visited, _changed_481)
    while _changed_481[]
        _changed_481 = glam_release!(_changed_481, glam_args)
        _frontier_prev_482 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), ))
        (__G_T_471_stored_473, _G_T_471, _G_stored_474, _frontier_prev_482, G, frontier, level_idx, visited, ) = kernel_ae799eb2ff6544dc97ba682d2877ad17(frontier, visited, level_idx, __G_T_471_stored_473, _G_T_471, _G_stored_474, G, _frontier_prev_482, finch_size(frontier, 0))
        _frontier_stored_472 = glam_dimension_size(frontier, 0)
        _push_pull_cost_475 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _push_pull_cost_476 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _push_pull_condition_477 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_471_stored_473, _G_T_471, _G_stored_474, _frontier_prev_482, _push_pull_condition_477, G, frontier, level_idx, visited, ) = kernel_5d88fc020bd949b5ae8c27574845941d(_G_T_471, visited, _frontier_stored_472, __G_T_471_stored_473, G, _G_stored_474, _frontier_prev_482, frontier, level_idx, _push_pull_cost_475, _push_pull_cost_476, _push_pull_condition_477)
        _frontier_stored_472 = glam_release!(_frontier_stored_472, glam_args)
        _push_pull_cost_475 = glam_release!(_push_pull_cost_475, glam_args)
        _push_pull_cost_476 = glam_release!(_push_pull_cost_476, glam_args)
        if _push_pull_condition_477[]
            _push_pull_condition_477 = glam_release!(_push_pull_condition_477, glam_args)
            _frontier_467 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_G_T_471, 0), ))
            _short_circuit_656 = Finch.ShortCircuitScalar{false, Bool}()
            (__G_T_471_stored_473, _G_T_471, _G_stored_474, _frontier_467, _frontier_prev_482, G, level_idx, visited, ) = kernel_a9cc25b8aa174882bc39c9de12643293(frontier, _G_T_471, visited, __G_T_471_stored_473, _G_stored_474, _frontier_prev_482, G, level_idx, _frontier_467, _short_circuit_656, finch_size(frontier, 0), finch_size(_G_T_471, 0))
            _short_circuit_656 = glam_release!(_short_circuit_656, glam_args)
            frontier = glam_release!(frontier, glam_args)
        else
            _push_pull_condition_477 = glam_release!(_push_pull_condition_477, glam_args)
            _frontier_467 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
            (__G_T_471_stored_473, _G_T_471, _G_stored_474, _frontier_467, _frontier_prev_482, G, level_idx, visited, ) = kernel_5ef57376830c428888bcfb86c0d0a979(frontier, G, visited, __G_T_471_stored_473, _G_T_471, _G_stored_474, _frontier_prev_482, level_idx, _frontier_467, finch_size(frontier, 0), finch_size(G, 1))
            frontier = glam_release!(frontier, glam_args)
        end
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_467, 0), ))
        _changed_481 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_471_stored_473, _G_T_471, _G_stored_474, _changed_481, G, frontier, level_idx, visited, ) = kernel_47cb78f1369a4ef18af618ddb88fa0ae(_frontier_467, level_idx, _frontier_prev_482, __G_T_471_stored_473, _G_T_471, _G_stored_474, G, visited, frontier, _changed_481, finch_size(_frontier_467, 0), finch_size(frontier, 0))
        _frontier_467 = glam_release!(_frontier_467, glam_args)
        _frontier_prev_482 = glam_release!(_frontier_prev_482, glam_args)
    end
    _changed_481 = glam_release!(_changed_481, glam_args)
    return (visited, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = bfs(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
