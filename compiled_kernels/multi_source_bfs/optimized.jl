module Glam_multi_source_bfs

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#3 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#4 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#3, #init_arg#4, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_db5a0be14db346d7a1397463688f78fb(v0,v1,v2,v3)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#11 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#12 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#11, #init_arg#12, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = 1
        v9 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_a9277eee981a4b7e9b5f34eb40ba10ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v14,v15)
        v3 .= false
        for v16 = 1:v8
            for v17 = 1:v9
                if !isequal(v0[v17,v16],false)
                    v3[v17,v16] <<Finch.initwrite(false)>>= v0[v17,v16]
                end
            end
        end
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 1
        v5 .= false
        for v18 = 1:v14
            for v19 = 1:v15
                v5[] |= v3[v19,v18]
            end
        end
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v3,0)
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v3,1)
        return v6,v7,v1,v3,v2,v4,v5
    end
end)

# block kernel 2
# arguments: #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#13 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#10, #frontier_in_dense#13, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d1dbf66602a042a3a70f790c81385ac0(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= false
        return v0,v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 3
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#13 :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#0 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier_alt#10, #frontier_in_dense#13, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v11 = 1
        v12 = 1
        v14 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_bb5e6b0f1f2546038e3acbaf764d5c68(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v19,v20)
        for v21 = 1:v11
            for v22 = 1:v12
                v0[v22,v21] |= (v1[v22,v21] * v2[])
            end
        end
        v6 .= false
        for v23 = 1:v9
            for v24 = 1:v10
                v6[v24,v23] <<Finch.initwrite(false)>>= isequal(v0[v24,v23],0)
            end
        end
        v7 .= false
        for v25 = 1:v11
            for v26 = 1:v12
                if !isequal(v1[v26,v25],false)
                    for v27 = 1:v14
                        if !isequal(Finch.and(Finch.and(v1[v26,v25],v3[v27,v26]),v6[v27,v25]),false)
                            v7[v27,v25] |= Finch.and(Finch.and(v1[v26,v25],v3[v27,v26]),v6[v27,v25])
                        end
                    end
                end
            end
        end
        v2[] += 1
        v8 .= false
        for v28 = 1:v19
            for v29 = 1:v20
                v8[] |= v7[v29,v28]
            end
        end
        return v4,v5,v3,v7,v0,v2,v8
    end
end)

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#13 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#18_staged#135 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: #G_T#18, #frontier_alt#10, #frontier_in_dense#13, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_0388b2c177ab4bd39e3e9ab05051ea89(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v19,v20)
        v8 .= false
        for v21 = 1:v9
            for v22 = 1:v10
                if !isequal(v0[v22,v21],false)
                    v8[v21,v22] <<Finch.initwrite(false)>>= v0[v22,v21]
                end
            end
        end
        v7 .= false
        for v23 = 1:v19
            for v24 = 1:v20
                if !isequal(v8[v24,v23],false)
                    v7[v24,v23] <<Finch.initwrite(false)>>= v8[v24,v23]
                end
            end
        end
        return v7,v1,v2,v0,v3,v4,v5,v6
    end
end)

# block kernel 5
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#13 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#21 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#23 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier_alt#10, #frontier_in_dense#13, #push_pull_condition#23, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_4b52b21a81fb420397d20e125b57b062(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v26 = 1:v16
            for v27 = 1:v17
                v0[v27,v26] |= (v1[v27,v26] * v2[])
            end
        end
        v10 .= false
        for v28 = 1:v14
            for v29 = 1:v15
                v10[v29,v28] <<Finch.initwrite(false)>>= isequal(v0[v29,v28],0)
            end
        end
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v1,0),finch_size(v10,0)),1) * max(min(finch_size(v3,0),finch_size(v10,1)),1)) * max(min(finch_size(v1,1),v4[]),1))
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v1,0),finch_size(v10,0)),1) * max(min(finch_size(v1,1),finch_size(v5,0)),1)) * max(min(v6[],finch_size(v10,1)),1))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v11[] <= v12[])
        return v4,v7,v3,v6,v1,v8,v13,v5,v9,v0,v2,v10
    end
end)

# block kernel 6
# arguments: #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#13 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#252 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier#0, #frontier_alt#10, #frontier_in_dense#13, G, frontier, level, level_idx
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.ShortCircuitScalar{false, Bool}()
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_bb0b520670184038ac1fa27e3309fdb6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= false
        for v27 = 1:v13
            for v28 = 1:v15
                if !isequal(v2[v28,v27],false)
                    v12 .= false
                    for v29 = 1:v14
                        v12[] |= Finch.and(Finch.and(v0[v29,v27],v1[v29,v28]),v2[v28,v27])
                    end
                    if !isequal(v12[],false)
                        v11[v28,v27] |= v12[]
                    end
                end
            end
        end
        return v3,v4,v1,v5,v11,v0,v6,v7,v8,v9,v10
    end
end)

# block kernel 7
# arguments: #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#13 :: FiberTensorFType(ElementLevelFType(fv=False)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier#0, #frontier_alt#10, #frontier_in_dense#13, G, frontier, level, level_idx
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_7d945a03430c4e54b98a23b2c1deb842(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                if !isequal(v0[v27,v26],false)
                    for v28 = 1:v15
                        if !isequal(Finch.and(Finch.and(v0[v27,v26],v1[v28,v27]),v2[v28,v26]),false)
                            v11[v28,v26] |= Finch.and(Finch.and(v0[v27,v26],v1[v28,v27]),v2[v28,v26])
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v11,v0,v7,v1,v8,v9,v10
    end
end)

# block kernel 8
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#13 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier_alt#10, #frontier_in_dense#13, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = 1
        v12 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_fbb88ff7df464ea3b6b9452da88124d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v23 = 1:v13
            for v24 = 1:v14
                v0[v24,v23] |= (v1[v24,v23] * v2[])
            end
        end
        v10 .= false
        for v25 = 1:v11
            for v26 = 1:v12
                v10[v26,v25] <<Finch.initwrite(false)>>= isequal(v0[v26,v25],0)
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v0,v2,v10
    end
end)

# block kernel 9
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#25 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#13 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#28 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#29 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier_alt#10, #frontier_in_dense#13, #push_pull_condition#30, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ad37827679104571a10bbebdb44703d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(finch_size(v2,0),finch_size(v1,1)),1)) * max(min(v3[],v4[]),1))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= ((max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v3[],finch_size(v5,0)),1)) * max(min(v6[],finch_size(v1,1)),1))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v7,v4,v2,v6,v8,v9,v14,v5,v0,v10,v11,v1
    end
end)

# block kernel 10
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#13 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#379 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier#0, #frontier_alt#10, #frontier_in_dense#13, G, frontier, level, level_idx
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.ShortCircuitScalar{false, Bool}()
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_4af944a260b5414cbd7912a34b793e35(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= false
        for v27 = 1:v13
            for v28 = 1:v15
                if !isequal(v2[v28,v27],false)
                    v12 .= false
                    for v29 = 1:v14
                        v12[] |= Finch.and(Finch.and(v0[Finch.follow(v29),v27],v1[v29,v28]),v2[v28,v27])
                    end
                    if !isequal(v12[],false)
                        v11[v28,v27] |= v12[]
                    end
                end
            end
        end
        return v3,v4,v1,v5,v11,v6,v7,v8,v0,v9,v10
    end
end)

# block kernel 11
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#13 :: FiberTensorFType(ElementLevelFType(fv=False)), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#0 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier#0, #frontier_alt#10, #frontier_in_dense#13, G, frontier, level, level_idx
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_b34e230a1c2d4ce6b298504f1c97c675(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                if !isequal(v0[v27,v26],false)
                    for v28 = 1:v15
                        if !isequal(Finch.and(Finch.and(v0[v27,v26],v1[v28,v27]),v2[v28,v26]),false)
                            v11[v28,v26] |= Finch.and(Finch.and(v0[v27,v26],v1[v28,v27]),v2[v28,v26])
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v11,v7,v8,v1,v0,v9,v10
    end
end)

# block kernel 12
# arguments: #frontier#0 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_nnz#16 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#15 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier_alt#10, #frontier_to_sparse#15, #frontier_use_dense#14, G, frontier, level, level_idx
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_7cce9d341cea4d0c81ab08150eb9aca1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v23,v24)
        v9 .= false
        for v25 = 1:v13
            for v26 = 1:v14
                v9[v26,v25] <<Finch.initwrite(false)>>= v0[v26,v25]
            end
        end
        v10 .= 0
        for v27 = 1:v23
            for v28 = 1:v24
                v10[] += !isequal(v9[v28,v27],false)
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > (0.01 * (finch_size(v9,0) * finch_size(v9,1))))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v1,v2,v3,v4,v9,v12,v11,v5,v6,v7,v8
    end
end)

# block kernel 13
# arguments: #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier_alt#10, #frontier_use_dense#14, G, frontier, level, level_idx
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_a46e8e65391f4906bf02b41d6014cd32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        for v20 = 1:v10
            for v21 = 1:v11
                if !isequal(v0[v21,v20],false)
                    v9[v21,v20] <<Finch.initwrite(false)>>= v0[v21,v20]
                end
            end
        end
        return v1,v2,v3,v4,v0,v5,v6,v9,v7,v8
    end
end)

# block kernel 14
# arguments: #frontier#0 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier#0, #frontier_alt#10, G, frontier, level, level_idx
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_ff4e0f96de564029b57885d3427853d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        for v22 = 1:v10
            for v23 = 1:v11
                if !isequal(v0[v23,v22],false)
                    v9[v23,v22] <<Finch.initwrite(false)>>= v0[v23,v22]
                end
            end
        end
        return v1,v2,v3,v4,v0,v5,v6,v9,v7,v8
    end
end)

# block kernel 15
# arguments: #frontier_stored#17 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#0 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier#0, #frontier_alt#10, #frontier_use_dense#14, G, frontier, level, level_idx
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9dfe8224308248f79031abf36c524487(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v0[] > (0.01 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v11,v8,v1,v9,v10
    end
end)

# block kernel 16
# arguments: #frontier#0 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier_alt#10, #frontier_use_dense#14, G, frontier, level, level_idx
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_4514bebf373540cd9b8151e830f1fecd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        for v23 = 1:v11
            for v24 = 1:v12
                v10[v24,v23] <<Finch.initwrite(false)>>= v0[v24,v23]
            end
        end
        return v1,v2,v3,v4,v10,v5,v6,v7,v8,v9
    end
end)

# block kernel 17
# arguments: #frontier_use_dense#14 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_in_dense#13 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier_alt#10, #frontier_in_dense#13, #frontier_use_dense#14, G, frontier, level, level_idx
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_27ee69cf33104f07a7a3a1bff45f9fa9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v10,v0,v7,v8,v9,v1
    end
end)

# block kernel 18
# arguments: #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#13 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier_alt#10, #frontier_in_dense#13, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_a8f73b665eb047e0bfe94df9f8b3b140(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        for v21 = 1:v11
            for v22 = 1:v12
                v10[] |= v0[v22,v21]
            end
        end
        return v1,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 19
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#18_stored#19 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24_stored#26 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#18 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#10 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#13 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#18_stored#19, ##G_T#24_stored#26, #G_T#18, #G_stored#20, #frontier_alt#10, #frontier_in_dense#13, G, frontier, level, level_idx, nonempty
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_a0a7c348b02a4c279bad93676d8b9e20(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        for v21 = 1:v11
            for v22 = 1:v12
                v10[] |= v0[v22,v21]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))

function multi_source_bfs(G, S)
    local _init_arg_3, _init_arg_4, level, frontier, level_idx, nonempty, _init_arg_11, _init_arg_12, _frontier_alt_10, _frontier_in_dense_13, unvisited, _frontier_0, __G_T_18_found_31, _G_T_18, __G_T_18_staged_135, _G_stored_20, __G_T_18_stored_19, __G_T_24_stored_26, _push_pull_cost_21, _push_pull_cost_22, _push_pull_condition_23, _short_circuit_252, _frontier_stored_25, _push_pull_cost_28, _push_pull_cost_29, _push_pull_condition_30, _short_circuit_379, _frontier_nnz_16, _frontier_use_dense_14, _frontier_to_sparse_15, _frontier_stored_17
    glam_args = (G, S, )
    _init_arg_3 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_4 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_3, _init_arg_4, G, S, ) = kernel_db5a0be14db346d7a1397463688f78fb(S, G, _init_arg_3, _init_arg_4)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_3[]) * Int(_init_arg_4[]))), Int(_init_arg_4[])), Int(_init_arg_3[])))
    _init_arg_3 = glam_release!(_init_arg_3, glam_args)
    _init_arg_4 = glam_release!(_init_arg_4, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_11 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_12 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_11, _init_arg_12, G, frontier, level, level_idx, nonempty, ) = kernel_a9277eee981a4b7e9b5f34eb40ba10ad(S, G, level, frontier, level_idx, nonempty, _init_arg_11, _init_arg_12, finch_size(S, 0), finch_size(S, 1), finch_size(frontier, 0), finch_size(frontier, 1))
    _frontier_alt_10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_11[]) * Int(_init_arg_12[]))), Int(_init_arg_12[])), Int(_init_arg_11[])))
    _init_arg_11 = glam_release!(_init_arg_11, glam_args)
    _init_arg_12 = glam_release!(_init_arg_12, glam_args)
    _frontier_in_dense_13 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_alt_10, _frontier_in_dense_13, G, frontier, level, level_idx, nonempty, ) = kernel_d1dbf66602a042a3a70f790c81385ac0(_frontier_alt_10, G, frontier, level, level_idx, nonempty, _frontier_in_dense_13)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), finch_size(level, 1), ))
        _frontier_0 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(level, 0), finch_size(level, 1), ))
        nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(frontier, glam_args)
        (_frontier_alt_10, _frontier_in_dense_13, G, frontier, level, level_idx, nonempty, ) = kernel_bb5e6b0f1f2546038e3acbaf764d5c68(level, frontier, level_idx, G, _frontier_alt_10, _frontier_in_dense_13, unvisited, _frontier_0, nonempty, finch_size(level, 0), finch_size(level, 1), finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1), finch_size(_frontier_0, 0), finch_size(_frontier_0, 1))
        unvisited = glam_release!(unvisited, glam_args)
        __G_T_18_found_31 = glam_has_transpose(G, (1, 0,))
        if __G_T_18_found_31[]
            __G_T_18_found_31 = glam_release!(__G_T_18_found_31, glam_args)
            _G_T_18 = glam_transpose(G, (1, 0,))
        else
            __G_T_18_found_31 = glam_release!(__G_T_18_found_31, glam_args)
            _G_T_18 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), finch_size(G, 0), ))
            __G_T_18_staged_135 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), finch_size(G, 0), ))
            (_G_T_18, _frontier_alt_10, _frontier_in_dense_13, G, frontier, level, level_idx, nonempty, ) = kernel_0388b2c177ab4bd39e3e9ab05051ea89(G, _frontier_alt_10, _frontier_in_dense_13, frontier, level, level_idx, nonempty, _G_T_18, __G_T_18_staged_135, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_18_staged_135, 0), finch_size(__G_T_18_staged_135, 1))
            __G_T_18_staged_135 = glam_release!(__G_T_18_staged_135, glam_args)
        end
        _G_stored_20 = glam_dimension_size(G, 1)
        __G_T_18_stored_19 = glam_dimension_size(_G_T_18, 1)
        __G_T_24_stored_26 = glam_dimension_size(_G_T_18, 1)
        while nonempty[]
            nonempty = glam_release!(nonempty, glam_args)
            if _frontier_in_dense_13[]
                unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), finch_size(level, 1), ))
                _push_pull_cost_21 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_cost_22 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_condition_23 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_alt_10, _frontier_in_dense_13, _push_pull_condition_23, G, frontier, level, level_idx, unvisited, ) = kernel_4b52b21a81fb420397d20e125b57b062(level, _frontier_alt_10, level_idx, _G_T_18, __G_T_18_stored_19, G, _G_stored_20, __G_T_24_stored_26, _frontier_in_dense_13, frontier, unvisited, _push_pull_cost_21, _push_pull_cost_22, _push_pull_condition_23, finch_size(level, 0), finch_size(level, 1), finch_size(_frontier_alt_10, 0), finch_size(_frontier_alt_10, 1))
                _push_pull_cost_21 = glam_release!(_push_pull_cost_21, glam_args)
                _push_pull_cost_22 = glam_release!(_push_pull_cost_22, glam_args)
                if _push_pull_condition_23[]
                    _push_pull_condition_23 = glam_release!(_push_pull_condition_23, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_10, 0), finch_size(_G_T_18, 0), ))
                    _short_circuit_252 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_0, _frontier_alt_10, _frontier_in_dense_13, G, frontier, level, level_idx, ) = kernel_bb0b520670184038ac1fa27e3309fdb6(_frontier_alt_10, _G_T_18, unvisited, __G_T_18_stored_19, __G_T_24_stored_26, _G_stored_20, _frontier_in_dense_13, G, frontier, level, level_idx, _frontier_0, _short_circuit_252, finch_size(_frontier_alt_10, 0), finch_size(_frontier_alt_10, 1), finch_size(_G_T_18, 0))
                    _short_circuit_252 = glam_release!(_short_circuit_252, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                else
                    _push_pull_condition_23 = glam_release!(_push_pull_condition_23, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_10, 0), finch_size(G, 1), ))
                    (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_0, _frontier_alt_10, _frontier_in_dense_13, G, frontier, level, level_idx, ) = kernel_7d945a03430c4e54b98a23b2c1deb842(_frontier_alt_10, G, unvisited, __G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_in_dense_13, frontier, level, level_idx, _frontier_0, finch_size(_frontier_alt_10, 0), finch_size(_frontier_alt_10, 1), finch_size(G, 1))
                    unvisited = glam_release!(unvisited, glam_args)
                end
            else
                unvisited = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(level, 0), finch_size(level, 1), ))
                (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_alt_10, _frontier_in_dense_13, G, frontier, level, level_idx, unvisited, ) = kernel_fbb88ff7df464ea3b6b9452da88124d0(level, frontier, level_idx, __G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_alt_10, _frontier_in_dense_13, G, unvisited, finch_size(level, 0), finch_size(level, 1), finch_size(frontier, 0), finch_size(frontier, 1))
                _frontier_stored_25 = glam_dimension_size(frontier, 1)
                _push_pull_cost_28 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_cost_29 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_condition_30 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_alt_10, _frontier_in_dense_13, _push_pull_condition_30, G, frontier, level, level_idx, unvisited, ) = kernel_ad37827679104571a10bbebdb44703d6(frontier, unvisited, _G_T_18, _frontier_stored_25, __G_T_24_stored_26, G, _G_stored_20, __G_T_18_stored_19, _frontier_alt_10, _frontier_in_dense_13, level, level_idx, _push_pull_cost_28, _push_pull_cost_29, _push_pull_condition_30)
                _frontier_stored_25 = glam_release!(_frontier_stored_25, glam_args)
                _push_pull_cost_28 = glam_release!(_push_pull_cost_28, glam_args)
                _push_pull_cost_29 = glam_release!(_push_pull_cost_29, glam_args)
                if _push_pull_condition_30[]
                    _push_pull_condition_30 = glam_release!(_push_pull_condition_30, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(_G_T_18, 0), ))
                    _short_circuit_379 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_0, _frontier_alt_10, _frontier_in_dense_13, G, frontier, level, level_idx, ) = kernel_4af944a260b5414cbd7912a34b793e35(frontier, _G_T_18, unvisited, __G_T_18_stored_19, __G_T_24_stored_26, _G_stored_20, _frontier_alt_10, _frontier_in_dense_13, G, level, level_idx, _frontier_0, _short_circuit_379, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_18, 0))
                    _short_circuit_379 = glam_release!(_short_circuit_379, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                else
                    _push_pull_condition_30 = glam_release!(_push_pull_condition_30, glam_args)
                    _frontier_0 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_0, _frontier_alt_10, _frontier_in_dense_13, G, frontier, level, level_idx, ) = kernel_b34e230a1c2d4ce6b298504f1c97c675(frontier, G, unvisited, __G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_alt_10, _frontier_in_dense_13, level, level_idx, _frontier_0, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    unvisited = glam_release!(unvisited, glam_args)
                end
            end
            if _frontier_in_dense_13[]
                _frontier_in_dense_13 = glam_release!(_frontier_in_dense_13, glam_args)
                _frontier_alt_10 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), finch_size(_frontier_0, 1), ))
                _frontier_nnz_16 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _frontier_use_dense_14 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_15 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_alt_10, _frontier_to_sparse_15, _frontier_use_dense_14, G, frontier, level, level_idx, ) = kernel_7cce9d341cea4d0c81ab08150eb9aca1(_frontier_0, __G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, G, frontier, level, level_idx, _frontier_alt_10, _frontier_nnz_16, _frontier_use_dense_14, _frontier_to_sparse_15, finch_size(_frontier_0, 0), finch_size(_frontier_0, 1), finch_size(_frontier_alt_10, 0), finch_size(_frontier_alt_10, 1))
                _frontier_0 = glam_release!(_frontier_0, glam_args)
                _frontier_nnz_16 = glam_release!(_frontier_nnz_16, glam_args)
                if _frontier_to_sparse_15[]
                    _frontier_to_sparse_15 = glam_release!(_frontier_to_sparse_15, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_10, 0), finch_size(_frontier_alt_10, 1), ))
                    (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_alt_10, _frontier_use_dense_14, G, frontier, level, level_idx, ) = kernel_a46e8e65391f4906bf02b41d6014cd32(_frontier_alt_10, __G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_use_dense_14, G, level, level_idx, frontier, finch_size(_frontier_alt_10, 0), finch_size(_frontier_alt_10, 1))
                else
                    _frontier_to_sparse_15 = glam_release!(_frontier_to_sparse_15, glam_args)
                end
            else
                _frontier_in_dense_13 = glam_release!(_frontier_in_dense_13, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_0, 0), finch_size(_frontier_0, 1), ))
                (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_0, _frontier_alt_10, G, frontier, level, level_idx, ) = kernel_ff4e0f96de564029b57885d3427853d4(_frontier_0, __G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_alt_10, G, level, level_idx, frontier, finch_size(_frontier_0, 0), finch_size(_frontier_0, 1))
                _frontier_stored_17 = glam_dimension_size(frontier, 1)
                _frontier_use_dense_14 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_0, _frontier_alt_10, _frontier_use_dense_14, G, frontier, level, level_idx, ) = kernel_9dfe8224308248f79031abf36c524487(_frontier_stored_17, frontier, __G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_0, _frontier_alt_10, G, level, level_idx, _frontier_use_dense_14)
                _frontier_stored_17 = glam_release!(_frontier_stored_17, glam_args)
                if _frontier_use_dense_14[]
                    _frontier_alt_10 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_frontier_0, 0), finch_size(_frontier_0, 1), ))
                    (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_alt_10, _frontier_use_dense_14, G, frontier, level, level_idx, ) = kernel_4514bebf373540cd9b8151e830f1fecd(_frontier_0, __G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_use_dense_14, G, frontier, level, level_idx, _frontier_alt_10, finch_size(_frontier_0, 0), finch_size(_frontier_0, 1))
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                else
                    _frontier_0 = glam_release!(_frontier_0, glam_args)
                end
            end
            _frontier_in_dense_13 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_alt_10, _frontier_in_dense_13, _frontier_use_dense_14, G, frontier, level, level_idx, ) = kernel_27ee69cf33104f07a7a3a1bff45f9fa9(_frontier_use_dense_14, level_idx, __G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_alt_10, G, frontier, level, _frontier_in_dense_13)
            if _frontier_use_dense_14[]
                _frontier_use_dense_14 = glam_release!(_frontier_use_dense_14, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_alt_10, _frontier_in_dense_13, G, frontier, level, level_idx, nonempty, ) = kernel_a8f73b665eb047e0bfe94df9f8b3b140(_frontier_alt_10, __G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_in_dense_13, G, frontier, level, level_idx, nonempty, finch_size(_frontier_alt_10, 0), finch_size(_frontier_alt_10, 1))
            else
                _frontier_use_dense_14 = glam_release!(_frontier_use_dense_14, glam_args)
                nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_alt_10, _frontier_in_dense_13, G, frontier, level, level_idx, nonempty, ) = kernel_a0a7c348b02a4c279bad93676d8b9e20(frontier, __G_T_18_stored_19, __G_T_24_stored_26, _G_T_18, _G_stored_20, _frontier_alt_10, _frontier_in_dense_13, G, level, level_idx, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
            end
        end
        nonempty = glam_release!(nonempty, glam_args)
        break
    end
    nonempty = glam_release!(nonempty, glam_args)
    _frontier_alt_10 = glam_release!(_frontier_alt_10, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    if _frontier_in_dense_13[]
        _frontier_in_dense_13 = glam_release!(_frontier_in_dense_13, glam_args)
    else
        _frontier_in_dense_13 = glam_release!(_frontier_in_dense_13, glam_args)
    end
    return (level, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = multi_source_bfs(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
