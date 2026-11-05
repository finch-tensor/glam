module Glam_multi_source_sssp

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#32418 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#32419 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#32419, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = 1
        v6 = 1
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_409c7afab1ee4f419de2b0be577b5309(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v2 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v2[v12,v11] <<Finch.initwrite(Inf)>>= ifelse(v0[v12,v11],0.0,Inf)
            end
        end
        v3 .= true
        for v13 = 1:v7
            for v14 = 1:v8
                v3[] &= (0 <= v1[v14,v13])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v3[]
        return v4,v2,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#32383 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#32384 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#32379, #init_arg#32383, #init_arg#32384, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_14766a7b0e9a4f07b25a876c555dd268(v0,v1,v2,v3,v4,v5,v6,v7)
        v2 .= 0.0
        v2[] <<Finch.initwrite(0.0)>>= 2.0
        v3 .= Inf
        for v10 = 1:v6
            for v11 = 1:v7
                v3[] <<min>>= v0[v11,v10]
            end
        end
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v4,v5,v3,v0,v1
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#32393 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#32417 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#32381, #condition#32417, #delta#32379, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_8349072688e745c0a48b640cecab7287(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= true
        for v13 = 1:v7
            for v14 = 1:v8
                v5[] &= Finch.or(isequal(v0[v14,v13],Inf),!((v1[] <= v0[v14,v13])))
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v5[]
        return v2,v6,v1,v3,v4,v0
    end
end)

# block kernel 3
# arguments: #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#32395 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32403 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#32426 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#32427 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#32394, #condition#32403, #delta#32379, #init_arg#32426, #init_arg#32427, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_b3052e7379e844869e50f1ae2bdeeee2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 0
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v5,v7,v1,v8,v9,v2,v3,v4
    end
end)

# block kernel 4
# arguments: #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#32396 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32402 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, #D_bucket#32381, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #condition#32402, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_0da6653c34f244758e9c143681761952(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v25,v26)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v14 .= Inf
        for v27 = 1:v17
            for v28 = 1:v18
                v14[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v28,v27] >= v12[]),(v3[v28,v27] < v13[])),v3[v28,v27],Inf)
            end
        end
        v15 .= 0
        for v29 = 1:v25
            for v30 = 1:v26
                v15[] += !isequal(v14[v30,v29],Inf)
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v4,v5,v6,v7,v14,v8,v9,v10,v1,v16,v2,v13,v12,v0,v3,v11
    end
end)

# block kernel 5
# arguments: #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#32484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#32485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#32486 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, #D_bucket#32381, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #push_pull_condition#32486, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_c56bcd341b7d47d3910ac5c7e7b12a75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v15 .= Inf
        for v31 = 1:v19
            for v32 = 1:v20
                v15[v32,v31] <<Finch.initwrite(Inf)>>= v0[v32,v31]
            end
        end
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(finch_size(v0,1),v2[]),1))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v3,0)),1)) * max(v4[],1))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v2,v5,v6,v7,v0,v15,v1,v4,v8,v9,v10,v11,v12,v18,v13,v14,v3
    end
end)

# block kernel 6
# arguments: #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32399 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#32805 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, #D_bucket_prev#32382, #D_reached#32399, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_f01ae5d6836f4169ba26c2e79f101807(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= Inf
        for v32 = 1:v18
            for v33 = 1:v20
                v17 .= Inf
                for v34 = 1:v19
                    v17[] <<min>>= (v0[v34,v32] + v1[v34,v33])
                end
                if !isequal(v17[],Inf)
                    v16[v33,v32] <<min>>= v17[]
                end
            end
        end
        return v2,v3,v4,v5,v6,v16,v1,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 7
# arguments: #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32399 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, #D_bucket_prev#32382, #D_reached#32399, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_e5196b0f89a34cac9f9fded0c4d6fd84(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v16 .= Inf
        for v31 = 1:v17
            for v32 = 1:v18
                if !isequal(v0[v32,v31],Inf)
                    for v33 = 1:v20
                        if !isequal((v0[v32,v31] + v1[v33,v32]),Inf)
                            v16[v33,v31] <<min>>= (v0[v32,v31] + v1[v33,v32])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1
    end
end)

# block kernel 8
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32399 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#32396 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32402 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#32437 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#32438 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, #D_bucket#32381, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #condition#32402, #delta#32379, #hi#32398, #init_arg#32437, #init_arg#32438, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_917f2a6f7e6449edb10ff73e37ee327e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v33,v34)
        for v35 = 1:v23
            for v36 = 1:v24
                v0[v36,v35] <<min>>= v1[v36,v35]
            end
        end
        v16 .= Inf
        for v37 = 1:v21
            for v38 = 1:v22
                v16[v38,v37] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v38,v37] >= v2[]),(v0[v38,v37] < v3[])),v0[v38,v37],Inf)
            end
        end
        v17 .= 0
        for v39 = 1:v33
            for v40 = 1:v34
                v17[] += !isequal(v16[v40,v39],v4[v40,v39])
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        v20 .= 0
        v20[] <<Finch.initwrite(0)>>= finch_size(v5,1)
        return v6,v7,v8,v9,v16,v4,v10,v11,v5,v12,v18,v13,v3,v19,v20,v2,v14,v0,v15
    end
end)

# block kernel 9
# arguments: ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32402 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_dense#32439, #D_bucket#32381, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #condition#32402, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cb8d8cb7fac64835893d96bf1677029a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 10
# arguments: #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#32490 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#32491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#32492 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_dense#32439, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #push_pull_condition#32492, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v22 = 1
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_2cb8eef0cfa644edb6f8b45fb4ffa7bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v33,v34)
        v17 .= Inf
        for v35 = 1:v21
            for v36 = 1:v22
                v17[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v36,v35],v1[v36,v35]),v1[v36,v35],Inf)
            end
        end
        for v37 = 1:v33
            for v38 = 1:v34
                if !isequal(v17[v38,v37],Inf)
                    v0[v38,v37] := v1[v38,v37]
                end
            end
        end
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v17,0),1) * max(finch_size(v2,0),1)) * max(min(finch_size(v17,1),v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v17,0),1) * max(min(finch_size(v17,1),finch_size(v4,0)),1)) * max(v5[],1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v3,v7,v8,v9,v10,v0,v2,v5,v17,v11,v12,v13,v14,v20,v15,v16,v4
    end
end)

# block kernel 11
# arguments: #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32399 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#33124 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_dense#32439, #D_bucket_prev#32382, #D_reached#32399, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.ShortCircuitScalar{Inf, Float64}()
        v19 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_1e8055f116434df29d851e1fc4144dc8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= Inf
        for v33 = 1:v19
            for v34 = 1:v21
                v18 .= Inf
                for v35 = 1:v20
                    v18[] <<min>>= (v0[v35,v33] + v1[v35,v34])
                end
                if !isequal(v18[],Inf)
                    v17[v34,v33] <<min>>= v18[]
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v17,v1,v9,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 12
# arguments: #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32399 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_dense#32439, #D_bucket_prev#32382, #D_reached#32399, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_249e4318bc224390926eba87d3f8c26f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v17 .= Inf
        for v32 = 1:v18
            for v33 = 1:v19
                if !isequal(v0[v33,v32],Inf)
                    for v34 = 1:v21
                        if !isequal((v0[v33,v32] + v1[v34,v33]),Inf)
                            v17[v34,v32] <<min>>= (v0[v33,v32] + v1[v34,v33])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v17,v9,v10,v0,v11,v12,v13,v14,v15,v16,v1
    end
end)

# block kernel 13
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32399 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#32396 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32402 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_dense#32439, #D_bucket#32381, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #condition#32402, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v35 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_cad9db5a583c4783ab178d2133ffe3e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v35,v36)
        for v37 = 1:v23
            for v38 = 1:v24
                v0[v38,v37] <<min>>= v1[v38,v37]
            end
        end
        v18 .= Inf
        for v39 = 1:v21
            for v40 = 1:v22
                v18[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v40,v39] >= v2[]),(v0[v40,v39] < v3[])),v0[v40,v39],Inf)
            end
        end
        v19 .= 0
        for v41 = 1:v35
            for v42 = 1:v36
                v19[] += !isequal(v18[v42,v41],v4[v42,v41])
            end
        end
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v19[] > 0)
        return v5,v6,v7,v8,v9,v10,v18,v4,v11,v12,v13,v14,v20,v15,v3,v2,v16,v0,v17
    end
end)

# block kernel 14
# arguments: #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_nnz#32442 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#32420_use_dense#32440 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32420_to_sparse#32441 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_to_sparse#32441, ##active#32420_use_dense#32440, #D_bucket#32381, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v32 = 1
        v33 = 1
    Finch.@finch_kernel function kernel_b959f5e2d13a44fb9f1712d754f6a79f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v32,v33)
        v16 .= Inf
        for v34 = 1:v20
            for v35 = 1:v21
                v16[v35,v34] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v35,v34],v1[v35,v34]),v1[v35,v34],Inf)
            end
        end
        v17 .= 0
        for v36 = 1:v32
            for v37 = 1:v33
                v17[] += !isequal(v16[v37,v36],Inf)
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > (0.1 * (finch_size(v16,0) * finch_size(v16,1))))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v19,v18,v1,v0,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 15
# arguments: #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_use_dense#32440 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_use_dense#32440, #D_bucket#32381, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_390551b83c20407faff887fb6ff564a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= Inf
        for v32 = 1:v18
            for v33 = 1:v19
                if !isequal(v0[v33,v32],Inf)
                    v17[v33,v32] <<Finch.initwrite(Inf)>>= v0[v33,v32]
                end
            end
        end
        return v1,v2,v3,v4,v17,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 16
# arguments: #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, #D_bucket#32381, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_ccd5ecd779c34eb79ad1c8427962f121(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v31 = 1:v17
            for v32 = 1:v18
                if !isequal(ifelse(!isequal(v0[v32,v31],v1[v32,v31]),v1[v32,v31],Inf),Inf)
                    v16[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v32,v31],v1[v32,v31]),v1[v32,v31],Inf)
                end
            end
        end
        return v2,v3,v4,v5,v16,v1,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 17
# arguments: ##active#32420_stored#32443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_use_dense#32440 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_use_dense#32440, #D_bucket#32381, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9737b2771c5c48b5ac1666cf07b999ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v1,v18,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 18
# arguments: ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_use_dense#32440 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_use_dense#32440, #D_bucket#32381, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_568560ab5357463d885a84ce0e1a5c78(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= Inf
        for v32 = 1:v18
            for v33 = 1:v19
                v17[v33,v32] <<Finch.initwrite(Inf)>>= v0[v33,v32]
            end
        end
        return v1,v2,v3,v4,v0,v5,v6,v7,v8,v9,v17,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 19
# arguments: ##active#32420_use_dense#32440 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_dense#32439, ##active#32420_use_dense#32440, #D_bucket#32381, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_302297bf49284c56921cba89dad11194(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v18,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 20
# arguments: #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#32496 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#32497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#32498 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_dense#32439, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #push_pull_condition#32498, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_159de5c7c1694f1b99b63022d4454b54(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        for v35 = 1:v21
            for v36 = 1:v22
                if !isequal(v0[v36,v35],Inf)
                    v2[v36,v35] := v1[v36,v35]
                end
            end
        end
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v3,0),1)) * max(min(finch_size(v0,1),v4[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v5,0)),1)) * max(v6[],1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v7,v8,v4,v9,v10,v11,v2,v3,v6,v0,v12,v13,v14,v15,v20,v16,v17,v5
    end
end)

# block kernel 21
# arguments: #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32399 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#33787 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_dense#32439, #D_bucket_prev#32382, #D_reached#32399, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
# reuses kernel_1e8055f116434df29d851e1fc4144dc8

# block kernel 22
# arguments: #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32399 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_dense#32439, #D_bucket_prev#32382, #D_reached#32399, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
# reuses kernel_249e4318bc224390926eba87d3f8c26f

# block kernel 23
# arguments: ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_dense#32439, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_91cb5c13167645cca10cff15fc4fc008(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        for v32 = 1:v18
            for v33 = 1:v19
                if !isequal(v0[v33,v32],Inf)
                    v2[v33,v32] := v1[v33,v32]
                end
            end
        end
        return v3,v4,v5,v6,v0,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 24
# arguments: ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#32420_alt#32436_stored#32500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#32503 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#32504 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#32505 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_dense#32439, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #push_pull_condition#32505, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_43565dfc7a4b4c48a33b539f67991af1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v7,v8,v3,v0,v9,v10,v1,v5,v11,v12,v13,v14,v15,v20,v16,v17,v4
    end
end)

# block kernel 25
# arguments: ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32399 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#33950 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_dense#32439, #D_bucket_prev#32382, #D_reached#32399, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.ShortCircuitScalar{Inf, Float64}()
        v19 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_200efbf7f36e47dcbf3916b561e9eeb0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= Inf
        for v33 = 1:v19
            for v34 = 1:v21
                v18 .= Inf
                for v35 = 1:v20
                    v18[] <<min>>= (v0[Finch.follow(v35),v33] + v1[v35,v34])
                end
                if !isequal(v18[],Inf)
                    v17[v34,v33] <<min>>= v18[]
                end
            end
        end
        return v2,v3,v4,v5,v0,v6,v7,v17,v1,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 26
# arguments: ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32399 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_dense#32439, #D_bucket_prev#32382, #D_reached#32399, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_bd505d365b374a03bc0a99a842239814(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v17 .= Inf
        for v32 = 1:v18
            for v33 = 1:v19
                if !isequal(v0[v33,v32],Inf)
                    for v34 = 1:v21
                        if !isequal((v0[v33,v32] + v1[v34,v33]),Inf)
                            v17[v34,v32] <<min>>= (v0[v33,v32] + v1[v34,v33])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v0,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1
    end
end)

# block kernel 27
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32399 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#32397 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#32396 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32402 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_dense#32439, #D_bucket#32381, #D_bucket_prev#32382, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #condition#32402, #delta#32379, #hi#32398, #lo#32397, #start#32380, D, G
# reuses kernel_cad9db5a583c4783ab178d2133ffe3e5

# block kernel 28
# arguments: ##active#32420_in_dense#32439 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32420_in_alt#32444 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, ##active#32420_alt#32436, ##active#32420_in_alt#32444, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3ee0597c057944b89b0138da95586b79(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 29
# arguments: ##active#32420_alt#32436 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #delta#32379, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_c3cc6f05bbe346638c128126b8a935fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v23 = 1:v13
            for v24 = 1:v14
                v12[v24,v23] <<Finch.initwrite(Inf)>>= v0[v24,v23]
            end
        end
        return v1,v2,v3,v4,v5,v6,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 30
# arguments: #bucket#32394 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32481_stored#32482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32487_stored#32488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32493_stored#32494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32499_stored#32501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#32481 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32420 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#32395 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32403 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32481_stored#32482, ##G_T#32487_stored#32488, ##G_T#32493_stored#32494, ##G_T#32499_stored#32501, #G_T#32481, #G_stored#32483, #active#32420, #bucket#32394, #condition#32403, #delta#32379, #start#32380, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_0956d51cf16f4ae7ae3140c41bc27279(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v0[] += 1
        v12 .= 0
        for v22 = 1:v14
            for v23 = 1:v15
                v12[] += Finch.and((v1[v23,v22] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v23,v22],Inf))
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v0,v13,v3,v2,v1,v11
    end
end)

# block kernel 31
# arguments: #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#32405 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32416 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#32390, #G_L#32387, #bucket#32404, #condition#32416, #delta#32379, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_613dfca938784def89002218b759f794(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v4 .= Inf
        for v17 = 1:v9
            for v18 = 1:v10
                if !isequal(ifelse(!((v0[] <= v1[v18,v17])),v1[v18,v17],Inf),Inf)
                    v4[v18,v17] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v1[v18,v17])),v1[v18,v17],Inf)
                end
            end
        end
        v5 .= Inf
        for v19 = 1:v9
            for v20 = 1:v10
                if !isequal(ifelse((v0[] <= v1[v20,v19]),v1[v20,v19],Inf),Inf)
                    v5[v20,v19] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v1[v20,v19]),v1[v20,v19],Inf)
                end
            end
        end
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= 0
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v5,v4,v6,v8,v0,v2,v3
    end
end)

# block kernel 32
# arguments: #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#32406 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#32381, #G_H#32390, #G_L#32387, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_f392e09281944353a23cc250a3b7c7eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v19 = 1:v11
            for v20 = 1:v12
                v8[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v20,v19] >= v6[]),(v3[v20,v19] < v7[])),v3[v20,v19],Inf)
            end
        end
        v9 .= 0
        for v21 = 1:v17
            for v22 = 1:v18
                v9[] += !isequal(v8[v22,v21],Inf)
            end
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v8,v4,v5,v1,v10,v2,v7,v6,v0,v3
    end
end)

# block kernel 33
# arguments: #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#32430 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#32431 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #bucket#32404, #delta#32379, #hi#32408, #init_arg#32430, #init_arg#32431, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_59a557ca8d1d4cef89af8d432e3a07c0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                v9[v23,v22] <<Finch.initwrite(Inf)>>= v0[v23,v22]
            end
        end
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v0,v9,v1,v2,v3,v4,v5,v10,v11,v6,v7,v8
    end
end)

# block kernel 34
# arguments: #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#32406 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#32446 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#32447 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #init_arg#32446, #init_arg#32447, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = 1
        v17 = 1
        v19 = 1
        v20 = 1
        v21 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_ba9cd47b93ac4af5bd6b772700cf3f43(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v21,v28,v29)
        v11 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                if !isequal(v0[v31,v30],Inf)
                    for v32 = 1:v19
                        if !isequal((v0[v31,v30] + v1[v32,v31]),Inf)
                            v11[v32,v30] <<min>>= (v0[v31,v30] + v1[v32,v31])
                        end
                    end
                end
            end
        end
        for v33 = 1:v28
            for v34 = 1:v29
                v2[v34,v33] <<min>>= v11[v34,v33]
            end
        end
        v0 .= Inf
        for v35 = 1:v20
            for v36 = 1:v21
                v0[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v36,v35] >= v3[]),(v2[v36,v35] < v4[])),v2[v36,v35],Inf)
            end
        end
        v12 .= 0
        for v37 = 1:v16
            for v38 = 1:v17
                v12[] += !isequal(v0[v38,v37],v5[v38,v37])
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= finch_size(v6,0)
        v15 .= 0
        v15[] <<Finch.initwrite(0)>>= finch_size(v6,1)
        return v0,v5,v7,v1,v8,v13,v9,v4,v14,v15,v3,v10,v2
    end
end)

# block kernel 35
# arguments: ##active#32421_alt#32445 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32448 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#32421_alt#32445, ##active#32421_in_dense#32448, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3e23e2b46514480982305c2973e20b3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 36
# arguments: #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32421_alt#32445 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32448 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#32406 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#32421_alt#32445, ##active#32421_in_dense#32448, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v28 = 1
        v29 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_45dfba06aff54cd7b796bcbac869f36a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v22,v23,v28,v29,v30,v31)
        v12 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                v12[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v33,v32],v1[v33,v32]),v1[v33,v32],Inf)
            end
        end
        for v34 = 1:v28
            for v35 = 1:v29
                if !isequal(v12[v35,v34],Inf)
                    v0[v35,v34] := v1[v35,v34]
                end
            end
        end
        v13 .= Inf
        for v36 = 1:v28
            for v37 = 1:v29
                if !isequal(v12[v37,v36],Inf)
                    for v38 = 1:v21
                        if !isequal((v12[v37,v36] + v2[v38,v37]),Inf)
                            v13[v38,v36] <<min>>= (v12[v37,v36] + v2[v38,v37])
                        end
                    end
                end
            end
        end
        for v39 = 1:v30
            for v40 = 1:v31
                v3[v40,v39] <<min>>= v13[v40,v39]
            end
        end
        v1 .= Inf
        for v41 = 1:v22
            for v42 = 1:v23
                v1[v42,v41] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v42,v41] >= v4[]),(v3[v42,v41] < v5[])),v3[v42,v41],Inf)
            end
        end
        v14 .= 0
        for v43 = 1:v18
            for v44 = 1:v19
                v14[] += !isequal(v1[v44,v43],v0[v44,v43])
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v6,v7,v1,v0,v8,v2,v12,v9,v15,v10,v5,v4,v11,v3
    end
end)

# block kernel 37
# arguments: #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32445 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_nnz#32451 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#32421_use_dense#32449 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32421_to_sparse#32450 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#32421_alt#32445, ##active#32421_to_sparse#32450, ##active#32421_use_dense#32449, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_74dd775463544ab39602ea0f4f3b4815(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
        v11 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                v11[v30,v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v30,v29],v1[v30,v29]),v1[v30,v29],Inf)
            end
        end
        v12 .= 0
        for v31 = 1:v27
            for v32 = 1:v28
                v12[] += !isequal(v11[v32,v31],Inf)
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > (0.1 * (finch_size(v11,0) * finch_size(v11,1))))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v2,v14,v13,v1,v0,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 38
# arguments: #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_use_dense#32449 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32445 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#32421_alt#32445, ##active#32421_use_dense#32449, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_93123422dda548e78e143917523c9614(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v0[v28,v27],Inf)
                    v12[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
                end
            end
        end
        return v12,v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 39
# arguments: #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32445 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#32421_alt#32445, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_32d22e19591f4244a6eb1631c6957ca0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v26 = 1:v12
            for v27 = 1:v13
                if !isequal(ifelse(!isequal(v0[v27,v26],v1[v27,v26]),v1[v27,v26],Inf),Inf)
                    v11[v27,v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v27,v26],v1[v27,v26]),v1[v27,v26],Inf)
                end
            end
        end
        return v11,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 40
# arguments: ##active#32421_stored#32452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32421_alt#32445 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_use_dense#32449 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#32421_alt#32445, ##active#32421_use_dense#32449, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_dad3e8b247d64844b85d4117faa93b78(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 41
# arguments: ##active#32421_alt#32445 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_use_dense#32449 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#32421_alt#32445, ##active#32421_use_dense#32449, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_8e03661645184343a55c23206816b87b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v12[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
            end
        end
        return v0,v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 42
# arguments: ##active#32421_use_dense#32449 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32421_alt#32445 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32448 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#32421_alt#32445, ##active#32421_in_dense#32448, ##active#32421_use_dense#32449, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3d51620d49f64a05b88b455efc105999(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 43
# arguments: #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32445 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32448 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#32421_alt#32445, ##active#32421_in_dense#32448, #D_bucket_prev#32382, #D_reached#32409, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_2feff46d4af84b31b55efb970e4ebcbf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],Inf)
                    v2[v31,v30] := v1[v31,v30]
                end
            end
        end
        v13 .= Inf
        for v32 = 1:v14
            for v33 = 1:v15
                if !isequal(v0[v33,v32],Inf)
                    for v34 = 1:v21
                        if !isequal((v0[v33,v32] + v3[v34,v33]),Inf)
                            v13[v34,v32] <<min>>= (v0[v33,v32] + v3[v34,v33])
                        end
                    end
                end
            end
        end
        return v4,v5,v2,v13,v6,v3,v0,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 44
# arguments: ##active#32421_alt#32445 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32448 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#32421_alt#32445, ##active#32421_in_dense#32448, #D_bucket_prev#32382, #D_reached#32409, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_12bb0c240e5b48c3a048bce1bf348c9e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(v0[v31,v30],Inf)
                    v2[v31,v30] := v1[v31,v30]
                end
            end
        end
        v13 .= Inf
        for v32 = 1:v14
            for v33 = 1:v15
                if !isequal(v0[v33,v32],Inf)
                    for v34 = 1:v21
                        if !isequal((v0[v33,v32] + v3[v34,v33]),Inf)
                            v13[v34,v32] <<min>>= (v0[v33,v32] + v3[v34,v33])
                        end
                    end
                end
            end
        end
        return v0,v4,v2,v13,v5,v3,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 45
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32445 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32448 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#32406 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#32421_alt#32445, ##active#32421_in_dense#32448, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_07b451fbc74f4c4c818381ef13bca493(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30,v31)
        for v32 = 1:v18
            for v33 = 1:v19
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        v13 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                v13[v35,v34] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v35,v34] >= v2[]),(v0[v35,v34] < v3[])),v0[v35,v34],Inf)
            end
        end
        v14 .= 0
        for v36 = 1:v30
            for v37 = 1:v31
                v14[] += !isequal(v13[v37,v36],v4[v37,v36])
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v5,v6,v13,v4,v7,v8,v9,v10,v15,v11,v3,v2,v12,v0
    end
end)

# block kernel 46
# arguments: ##active#32421_in_dense#32448 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_alt#32453 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#32421_in_alt#32453, #G_H#32390, #G_L#32387, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_de752c1fcb6a45b7874b4bf953cee1e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 47
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#32432 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#32433 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#32381_prev#32422, #D_bucket#32381, #G_H#32390, #G_L#32387, #bucket#32404, #delta#32379, #init_arg#32432, #init_arg#32433, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = 1
        v13 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_8f7c7cd0bef14e6eabd8c8ec3923e414(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18,v19)
        v8 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                v8[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf)
            end
        end
        v9 .= Inf
        for v24 = 1:v18
            for v25 = 1:v19
                v9[v25,v24] <<Finch.initwrite(Inf)>>= v8[v25,v24]
            end
        end
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v8,0)
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v8,1)
        return v9,v8,v3,v4,v5,v6,v10,v11,v7,v0
    end
end)

# block kernel 48
# arguments: #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#32412 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#32405 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32416 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#32428 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#32429 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#32381_prev#32422, #G_H#32390, #G_L#32387, #active#32423, #bucket#32404, #condition#32416, #delta#32379, #init_arg#32428, #init_arg#32429, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = 1
        v15 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_7a2b83371eb947f49cd1ed89202d934e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v19,v26,v27)
        v9 .= Inf
        for v28 = 1:v14
            for v29 = 1:v15
                if !isequal(v0[v29,v28],Inf)
                    for v30 = 1:v17
                        if !isequal((v0[v29,v28] + v1[v30,v29]),Inf)
                            v9[v30,v28] <<min>>= (v0[v29,v28] + v1[v30,v29])
                        end
                    end
                end
            end
        end
        for v31 = 1:v26
            for v32 = 1:v27
                v2[v32,v31] <<min>>= v9[v32,v31]
            end
        end
        v3[] += 1
        v10 .= 0
        for v33 = 1:v18
            for v34 = 1:v19
                v10[] += Finch.and((v2[v34,v33] >= (v4[] + (v3[] * v5[]))),!isequal(v2[v34,v33],Inf))
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v6,v1,v7,v8,v3,v11,v5,v12,v13,v4,v2
    end
end)

# block kernel 49
# arguments: #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32416 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#32464 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#32465 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#32381_prev#32422, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #condition#32416, #delta#32379, #init_arg#32464, #init_arg#32465, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_1f6bf910cafe4251bb8aa03c3c82cf2c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v3,v4,v5,v6,v7,v10,v11,v8,v9
    end
end)

# block kernel 50
# arguments: ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32416 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #condition#32416, #delta#32379, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5a9fb5f7a4fb4a6180dcb7eb987bfbea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 51
# arguments: #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#32406 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_1f2b6067c7c4438480033335ef0966e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                v12[v30,v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v30,v29] >= v10[]),(v3[v30,v29] < v11[])),v3[v30,v29],Inf)
            end
        end
        v13 .= 0
        for v31 = 1:v27
            for v32 = 1:v28
                v13[] += !isequal(v12[v32,v31],Inf)
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v5,v6,v12,v7,v8,v9,v1,v14,v2,v11,v10,v0,v3
    end
end)

# block kernel 52
# arguments: #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#32406 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#32455 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#32456 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #init_arg#32455, #init_arg#32456, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = 1
        v20 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v33 = 1
        v34 = 1
        v35 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_fb3217521b014baf8cda67f8fc741df7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v24,v33,v34,v35,v36)
        v14 .= Inf
        for v37 = 1:v33
            for v38 = 1:v34
                if !isequal(v13[v38,v37],Inf)
                    for v39 = 1:v22
                        if !isequal((v13[v38,v37] + v1[v39,v38]),Inf)
                            v14[v39,v37] <<min>>= (v13[v38,v37] + v1[v39,v38])
                        end
                    end
                end
            end
        end
        for v40 = 1:v35
            for v41 = 1:v36
                v2[v41,v40] <<min>>= v14[v41,v40]
            end
        end
        v0 .= Inf
        for v42 = 1:v23
            for v43 = 1:v24
                v0[v43,v42] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v43,v42] >= v3[]),(v2[v43,v42] < v4[])),v2[v43,v42],Inf)
            end
        end
        v15 .= 0
        for v44 = 1:v19
            for v45 = 1:v20
                v15[] += !isequal(v0[v45,v44],v13[v45,v44])
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        v18 .= 0
        v18[] <<Finch.initwrite(0)>>= finch_size(v5,1)
        return v6,v7,v8,v0,v13,v9,v1,v5,v10,v16,v11,v4,v17,v18,v3,v12,v2
    end
end)

# block kernel 53
# arguments: ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32457 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_in_dense#32457, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d8c719ae579546688f709cad9d04026f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 54
# arguments: #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32457 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#32406 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_in_dense#32457, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v24 = 1
        v25 = 1
        v26 = 1
        v35 = 1
        v36 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_cec42daeecb54409840ee5999f64a9d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v25,v26,v35,v36,v37,v38)
        v15 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                v15[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v40,v39],v1[v40,v39]),v1[v40,v39],Inf)
            end
        end
        for v41 = 1:v35
            for v42 = 1:v36
                if !isequal(v15[v42,v41],Inf)
                    v0[v42,v41] := v1[v42,v41]
                end
            end
        end
        v16 .= Inf
        for v43 = 1:v35
            for v44 = 1:v36
                if !isequal(v15[v44,v43],Inf)
                    for v45 = 1:v24
                        if !isequal((v15[v44,v43] + v2[v45,v44]),Inf)
                            v16[v45,v43] <<min>>= (v15[v44,v43] + v2[v45,v44])
                        end
                    end
                end
            end
        end
        for v46 = 1:v37
            for v47 = 1:v38
                v3[v47,v46] <<min>>= v16[v47,v46]
            end
        end
        v1 .= Inf
        for v48 = 1:v25
            for v49 = 1:v26
                v1[v49,v48] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v49,v48] >= v4[]),(v3[v49,v48] < v5[])),v3[v49,v48],Inf)
            end
        end
        v17 .= 0
        for v50 = 1:v21
            for v51 = 1:v22
                v17[] += !isequal(v1[v51,v50],v0[v51,v50])
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v6,v7,v8,v9,v10,v1,v0,v11,v2,v15,v12,v18,v13,v5,v4,v14,v3
    end
end)

# block kernel 55
# arguments: #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_nnz#32460 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#32421_use_dense#32458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32421_to_sparse#32459 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_to_sparse#32459, ##active#32421_use_dense#32458, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_b27079617be249adb2c0902ae5e11c38(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v34,v35)
        v14 .= Inf
        for v36 = 1:v18
            for v37 = 1:v19
                v14[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v37,v36],v1[v37,v36]),v1[v37,v36],Inf)
            end
        end
        v15 .= 0
        for v38 = 1:v34
            for v39 = 1:v35
                v15[] += !isequal(v14[v39,v38],Inf)
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > (0.1 * (finch_size(v14,0) * finch_size(v14,1))))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v17,v16,v4,v5,v1,v0,v6,v7,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 56
# arguments: #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_use_dense#32458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_use_dense#32458, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_7468004da16949ec884e0609e9f2d151(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                if !isequal(v0[v35,v34],Inf)
                    v15[v35,v34] <<Finch.initwrite(Inf)>>= v0[v35,v34]
                end
            end
        end
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 57
# arguments: #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_a95ea6da54b74787bc32dc353991be92(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        for v33 = 1:v15
            for v34 = 1:v16
                if !isequal(ifelse(!isequal(v0[v34,v33],v1[v34,v33]),v1[v34,v33],Inf),Inf)
                    v14[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v34,v33],v1[v34,v33]),v1[v34,v33],Inf)
                end
            end
        end
        return v2,v14,v3,v4,v1,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 58
# arguments: ##active#32421_stored#32461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_use_dense#32458 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_use_dense#32458, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7d169187fbf74749a84f2f8afa72cad6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 59
# arguments: ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_use_dense#32458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_use_dense#32458, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_3303d0c6e84a4cdcb125842adbe7bdbf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                v15[v35,v34] <<Finch.initwrite(Inf)>>= v0[v35,v34]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 60
# arguments: ##active#32421_use_dense#32458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32457 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_in_dense#32457, ##active#32421_use_dense#32458, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_793d8fc89942498eb20a00cae947daa3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 61
# arguments: #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32457 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_in_dense#32457, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket_prev#32382, #D_reached#32409, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_ec5fe77c0fba421798cfaf994cf50d55(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(v0[v38,v37],Inf)
                    v2[v38,v37] := v1[v38,v37]
                end
            end
        end
        v16 .= Inf
        for v39 = 1:v17
            for v40 = 1:v18
                if !isequal(v0[v40,v39],Inf)
                    for v41 = 1:v24
                        if !isequal((v0[v40,v39] + v3[v41,v40]),Inf)
                            v16[v41,v39] <<min>>= (v0[v40,v39] + v3[v41,v40])
                        end
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v2,v16,v9,v3,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 62
# arguments: ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32457 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_in_dense#32457, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket_prev#32382, #D_reached#32409, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_6eca3b8df0a34084a59ebcc00ae392a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(v0[v38,v37],Inf)
                    v2[v38,v37] := v1[v38,v37]
                end
            end
        end
        v16 .= Inf
        for v39 = 1:v17
            for v40 = 1:v18
                if !isequal(v0[v40,v39],Inf)
                    for v41 = 1:v24
                        if !isequal((v0[v40,v39] + v3[v41,v40]),Inf)
                            v16[v41,v39] <<min>>= (v0[v40,v39] + v3[v41,v40])
                        end
                    end
                end
            end
        end
        return v4,v0,v5,v6,v7,v2,v16,v8,v3,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 63
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32457 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#32406 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_in_dense#32457, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_ff759e156c7349feba65dbdd3279e0c4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v37,v38)
        for v39 = 1:v21
            for v40 = 1:v22
                v0[v40,v39] <<min>>= v1[v40,v39]
            end
        end
        v16 .= Inf
        for v41 = 1:v19
            for v42 = 1:v20
                v16[v42,v41] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v42,v41] >= v2[]),(v0[v42,v41] < v3[])),v0[v42,v41],Inf)
            end
        end
        v17 .= 0
        for v43 = 1:v37
            for v44 = 1:v38
                v17[] += !isequal(v16[v44,v43],v4[v44,v43])
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v5,v6,v7,v8,v9,v16,v4,v10,v11,v12,v13,v18,v14,v3,v2,v15,v0
    end
end)

# block kernel 64
# arguments: ##active#32421_in_dense#32457 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_alt#32462 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_in_alt#32462, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_df6692542c2644a78d92a629770cf498(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 65
# arguments: ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #G_H#32390, #G_L#32387, #active#32421, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_66715c3bbd3547719d535887c0aa9a88(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v12[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
            end
        end
        return v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 66
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#32412 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#32405 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32416 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #condition#32416, #delta#32379, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v22 = 1
        v31 = 1
        v32 = 1
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_c638fd0b736f46c8a79736ddd5439cc8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v31,v32,v33,v34)
        v12 .= Inf
        for v35 = 1:v17
            for v36 = 1:v18
                v12[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v36,v35] >= v1[]),(v0[v36,v35] < v2[])),v0[v36,v35],Inf)
            end
        end
        v13 .= Inf
        for v37 = 1:v19
            for v38 = 1:v20
                v13[v38,v37] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v38,v37],v12[v38,v37]),v12[v38,v37],Inf)
            end
        end
        for v39 = 1:v31
            for v40 = 1:v32
                if !isequal(v13[v40,v39],Inf)
                    v3[v40,v39] := v12[v40,v39]
                end
            end
        end
        v14 .= Inf
        for v41 = 1:v31
            for v42 = 1:v32
                if !isequal(v13[v42,v41],Inf)
                    for v43 = 1:v22
                        if !isequal((v13[v42,v41] + v4[v43,v42]),Inf)
                            v14[v43,v41] <<min>>= (v13[v42,v41] + v4[v43,v42])
                        end
                    end
                end
            end
        end
        for v44 = 1:v33
            for v45 = 1:v34
                v0[v45,v44] <<min>>= v14[v45,v44]
            end
        end
        v5[] += 1
        v15 .= 0
        for v46 = 1:v17
            for v47 = 1:v18
                v15[] += Finch.and((v0[v47,v46] >= (v6[] + (v5[] * v7[]))),!isequal(v0[v47,v46],Inf))
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v3,v8,v9,v4,v10,v11,v13,v5,v16,v7,v6,v0
    end
end)

# block kernel 67
# arguments: #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#32406 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_dc2d8aa5c5af422087e01f26b7f2610a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v30,v31)
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v13 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                v13[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v33,v32] >= v11[]),(v3[v33,v32] < v12[])),v3[v33,v32],Inf)
            end
        end
        v14 .= 0
        for v34 = 1:v30
            for v35 = 1:v31
                v14[] += !isequal(v13[v35,v34],Inf)
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v4,v5,v6,v13,v7,v8,v9,v10,v1,v15,v2,v12,v11,v0,v3
    end
end)

# block kernel 68
# arguments: #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#32406 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#32455 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#32456 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #init_arg#32455, #init_arg#32456, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = 1
        v21 = 1
        v23 = 1
        v24 = 1
        v25 = 1
        v36 = 1
        v37 = 1
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_47f3ce5d98174a0d9a85865af5fc1b9e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v24,v25,v36,v37,v38,v39)
        v15 .= Inf
        for v40 = 1:v36
            for v41 = 1:v37
                if !isequal(v14[v41,v40],Inf)
                    for v42 = 1:v23
                        if !isequal((v14[v41,v40] + v1[v42,v41]),Inf)
                            v15[v42,v40] <<min>>= (v14[v41,v40] + v1[v42,v41])
                        end
                    end
                end
            end
        end
        for v43 = 1:v38
            for v44 = 1:v39
                v2[v44,v43] <<min>>= v15[v44,v43]
            end
        end
        v0 .= Inf
        for v45 = 1:v24
            for v46 = 1:v25
                v0[v46,v45] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v46,v45] >= v3[]),(v2[v46,v45] < v4[])),v2[v46,v45],Inf)
            end
        end
        v16 .= 0
        for v47 = 1:v20
            for v48 = 1:v21
                v16[] += !isequal(v0[v48,v47],v14[v48,v47])
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        v18 .= 0
        v18[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= finch_size(v5,1)
        return v6,v7,v8,v0,v14,v9,v1,v5,v10,v11,v17,v12,v4,v18,v19,v3,v13,v2
    end
end)

# block kernel 69
# arguments: ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32457 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_in_dense#32457, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aa4cdbcb59564782a98a4dab1b6dbd9f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= true
        return v0,v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 70
# arguments: #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32457 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#32406 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_in_dense#32457, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v25 = 1
        v26 = 1
        v27 = 1
        v38 = 1
        v39 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_4a2fc258639f4c6aa50560a076518119(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v26,v27,v38,v39,v40,v41)
        v16 .= Inf
        for v42 = 1:v20
            for v43 = 1:v21
                v16[v43,v42] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v43,v42],v1[v43,v42]),v1[v43,v42],Inf)
            end
        end
        for v44 = 1:v38
            for v45 = 1:v39
                if !isequal(v16[v45,v44],Inf)
                    v0[v45,v44] := v1[v45,v44]
                end
            end
        end
        v17 .= Inf
        for v46 = 1:v38
            for v47 = 1:v39
                if !isequal(v16[v47,v46],Inf)
                    for v48 = 1:v25
                        if !isequal((v16[v47,v46] + v2[v48,v47]),Inf)
                            v17[v48,v46] <<min>>= (v16[v47,v46] + v2[v48,v47])
                        end
                    end
                end
            end
        end
        for v49 = 1:v40
            for v50 = 1:v41
                v3[v50,v49] <<min>>= v17[v50,v49]
            end
        end
        v1 .= Inf
        for v51 = 1:v26
            for v52 = 1:v27
                v1[v52,v51] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v52,v51] >= v4[]),(v3[v52,v51] < v5[])),v3[v52,v51],Inf)
            end
        end
        v18 .= 0
        for v53 = 1:v22
            for v54 = 1:v23
                v18[] += !isequal(v1[v54,v53],v0[v54,v53])
            end
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v6,v7,v8,v9,v10,v1,v0,v11,v2,v16,v12,v13,v19,v14,v5,v4,v15,v3
    end
end)

# block kernel 71
# arguments: #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_nnz#32460 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#32421_use_dense#32458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32421_to_sparse#32459 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_to_sparse#32459, ##active#32421_use_dense#32458, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_d5f1c3ece2514331a86828d37531d62b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v37,v38)
        v15 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                v15[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v40,v39],v1[v40,v39]),v1[v40,v39],Inf)
            end
        end
        v16 .= 0
        for v41 = 1:v37
            for v42 = 1:v38
                v16[] += !isequal(v15[v42,v41],Inf)
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * (finch_size(v15,0) * finch_size(v15,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v18,v17,v4,v5,v1,v0,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 72
# arguments: #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_use_dense#32458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_use_dense#32458, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_dd7b93c78103488e9a391cfa215615bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(v0[v38,v37],Inf)
                    v16[v38,v37] <<Finch.initwrite(Inf)>>= v0[v38,v37]
                end
            end
        end
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 73
# arguments: #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_18d8d16054174d4d857c979f618f8a4e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v36 = 1:v16
            for v37 = 1:v17
                if !isequal(ifelse(!isequal(v0[v37,v36],v1[v37,v36]),v1[v37,v36],Inf),Inf)
                    v15[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v37,v36],v1[v37,v36]),v1[v37,v36],Inf)
                end
            end
        end
        return v2,v15,v3,v4,v1,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 74
# arguments: ##active#32421_stored#32461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_use_dense#32458 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_use_dense#32458, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_418d6bd7a9a7439fa7480b8aa416c555(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 75
# arguments: ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_use_dense#32458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_use_dense#32458, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_72bd01163e6241b690d0a1e3bbd567ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                v16[v38,v37] <<Finch.initwrite(Inf)>>= v0[v38,v37]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 76
# arguments: ##active#32421_use_dense#32458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32457 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_in_dense#32457, ##active#32421_use_dense#32458, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_143ecea27c8b478faf31a9d27f48e138(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 77
# arguments: #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32457 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_in_dense#32457, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket_prev#32382, #D_reached#32409, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_c2ee3b6f13fc4f57ba4a7777c25c5981(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
        for v40 = 1:v18
            for v41 = 1:v19
                if !isequal(v0[v41,v40],Inf)
                    v2[v41,v40] := v1[v41,v40]
                end
            end
        end
        v17 .= Inf
        for v42 = 1:v18
            for v43 = 1:v19
                if !isequal(v0[v43,v42],Inf)
                    for v44 = 1:v25
                        if !isequal((v0[v43,v42] + v3[v44,v43]),Inf)
                            v17[v44,v42] <<min>>= (v0[v43,v42] + v3[v44,v43])
                        end
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v2,v17,v9,v3,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 78
# arguments: ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32457 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_in_dense#32457, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket_prev#32382, #D_reached#32409, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_269aa48245b04f40a7f6b5ef11e76da5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
        for v40 = 1:v18
            for v41 = 1:v19
                if !isequal(v0[v41,v40],Inf)
                    v2[v41,v40] := v1[v41,v40]
                end
            end
        end
        v17 .= Inf
        for v42 = 1:v18
            for v43 = 1:v19
                if !isequal(v0[v43,v42],Inf)
                    for v44 = 1:v25
                        if !isequal((v0[v43,v42] + v3[v44,v43]),Inf)
                            v17[v44,v42] <<min>>= (v0[v43,v42] + v3[v44,v43])
                        end
                    end
                end
            end
        end
        return v4,v0,v5,v6,v7,v2,v17,v8,v3,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 79
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#32409 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#32382 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_dense#32457 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#32406 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32415 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_in_dense#32457, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #D_bucket_prev#32382, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #condition#32415, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_edbd84a01dd14c2a91f7eaa97a626516(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v40,v41)
        for v42 = 1:v22
            for v43 = 1:v23
                v0[v43,v42] <<min>>= v1[v43,v42]
            end
        end
        v17 .= Inf
        for v44 = 1:v20
            for v45 = 1:v21
                v17[v45,v44] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v45,v44] >= v2[]),(v0[v45,v44] < v3[])),v0[v45,v44],Inf)
            end
        end
        v18 .= 0
        for v46 = 1:v40
            for v47 = 1:v41
                v18[] += !isequal(v17[v47,v46],v4[v47,v46])
            end
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v5,v6,v7,v8,v9,v17,v4,v10,v11,v12,v13,v14,v19,v15,v3,v2,v16,v0
    end
end)

# block kernel 80
# arguments: ##active#32421_in_dense#32457 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32421_in_alt#32462 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32421_alt#32454, ##active#32421_in_alt#32462, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_72a702fe085f4330abddfd7cf7ee0cb1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 81
# arguments: ##active#32421_alt#32454 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #hi#32408, #lo#32407, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_dfcfe6be66a14cf38dd8071c92e13dc5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                v13[v31,v30] <<Finch.initwrite(Inf)>>= v0[v31,v30]
            end
        end
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 82
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#32407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#32408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_bucket#32381, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_778c6231e55f48dbb446de257dd3b0e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                v13[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v31,v30] >= v1[]),(v0[v31,v30] < v2[])),v0[v31,v30],Inf)
            end
        end
        return v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v0
    end
end)

# block kernel 83
# arguments: ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_nnz#32469 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#32423_use_dense#32467 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32423_to_sparse#32468 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_to_sparse#32468, ##active#32423_use_dense#32467, #D_bucket#32381, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_e81d3dcb267145c6a912f38f1764c4e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v29)
        v10 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                v10[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31,v30],v1[v31,v30]),v1[v31,v30],Inf)
            end
        end
        v11 .= 0
        for v32 = 1:v28
            for v33 = 1:v29
                v11[] += !isequal(v10[v33,v32],Inf)
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v2,v13,v12,v1,v3,v4,v5,v10,v6,v7,v8,v9
    end
end)

# block kernel 84
# arguments: #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_use_dense#32467 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_use_dense#32467, #D_bucket#32381, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_21f6f5ab7b58475db5f9c40810956733(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],Inf)
                    v11[v29,v28] <<Finch.initwrite(Inf)>>= v0[v29,v28]
                end
            end
        end
        return v1,v11,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10
    end
end)

# block kernel 85
# arguments: ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, #D_bucket#32381, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_ff64dadefe714384ac7beb397a3e8fe9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v27 = 1:v11
            for v28 = 1:v12
                if !isequal(ifelse(!isequal(v0[v28,v27],v1[v28,v27]),v1[v28,v27],Inf),Inf)
                    v10[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v28,v27],v1[v28,v27]),v1[v28,v27],Inf)
                end
            end
        end
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 86
# arguments: ##active#32423_stored#32470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_use_dense#32467 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_use_dense#32467, #D_bucket#32381, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_34d8d9a8c4fd4a868100ed304a1192a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 87
# arguments: ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_use_dense#32467 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_use_dense#32467, #D_bucket#32381, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_ab8106dc69974a2fb58a3c1bf7e26f81(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(Inf)>>= v0[v29,v28]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 88
# arguments: ##active#32423_use_dense#32467 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_in_dense#32466, ##active#32423_use_dense#32467, #D_bucket#32381, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9cf858910dcd40599a1078dfa699d11e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 89
# arguments: #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#32412 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_reached_heavy#32412, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_d150429d548845069ade7baf43988f5d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        for v31 = 1:v13
            for v32 = 1:v14
                if !isequal(v0[v32,v31],Inf)
                    v2[v32,v31] := v1[v32,v31]
                end
            end
        end
        v12 .= Inf
        for v33 = 1:v13
            for v34 = 1:v14
                if !isequal(v0[v34,v33],Inf)
                    for v35 = 1:v20
                        if !isequal((v0[v34,v33] + v3[v35,v34]),Inf)
                            v12[v35,v33] <<min>>= (v0[v34,v33] + v3[v35,v34])
                        end
                    end
                end
            end
        end
        return v2,v4,v5,v12,v3,v6,v7,v0,v8,v9,v10,v11
    end
end)

# block kernel 90
# arguments: ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#32381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#32412 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #D_reached_heavy#32412, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #delta#32379, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_7f73ab85b55e46a9a270fe0a950eaeed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        for v31 = 1:v13
            for v32 = 1:v14
                if !isequal(v0[v32,v31],Inf)
                    v2[v32,v31] := v1[v32,v31]
                end
            end
        end
        v12 .= Inf
        for v33 = 1:v13
            for v34 = 1:v14
                if !isequal(v0[v34,v33],Inf)
                    for v35 = 1:v20
                        if !isequal((v0[v34,v33] + v3[v35,v34]),Inf)
                            v12[v35,v33] <<min>>= (v0[v34,v33] + v3[v35,v34])
                        end
                    end
                end
            end
        end
        return v2,v0,v4,v12,v3,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 91
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#32412 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#32404 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#32380 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#32379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#32381_prev#32422 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_alt#32463 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#32390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#32387 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32421 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32423 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#32405 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#32416 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#32381_prev#32422, ##active#32423_alt#32463, ##active#32423_in_dense#32466, #G_H#32390, #G_L#32387, #active#32421, #active#32423, #bucket#32404, #condition#32416, #delta#32379, #start#32380, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_0bc324a0ddaa41b2ba117559603210f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v30 = 1:v16
            for v31 = 1:v17
                v0[v31,v30] <<min>>= v1[v31,v30]
            end
        end
        v2[] += 1
        v12 .= 0
        for v32 = 1:v14
            for v33 = 1:v15
                v12[] += Finch.and((v0[v33,v32] >= (v3[] + (v2[] * v4[]))),!isequal(v0[v33,v32],Inf))
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        return v5,v6,v7,v8,v9,v10,v11,v2,v13,v4,v3,v0
    end
end)

# block kernel 92
# arguments: ##active#32423_in_dense#32466 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32423_in_alt#32471 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#32423_in_alt#32471, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_51ebdf984f7d433d8683630f2425588a(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 93
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#32537 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#32537, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2e0f94b318964c5db05a2722439d82a6(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 94
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#32434 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#32435 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#32424, #init_arg#32434, #init_arg#32435, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_a037e3e1c89142cab7da1717b64288a4(v0,v1,v2,v3,v4,v5,v6)
        v2 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v2[v12,v11] <<Finch.initwrite(Inf)>>= v0[v12,v11]
            end
        end
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v3,v4,v0,v1
    end
end)

# block kernel 95
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#32473 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#32474 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#32424, #init_arg#32473, #init_arg#32474, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = 1
        v8 = 1
        v10 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_8ef59bd34f904dccb55527892bc69795(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v15,v16)
        v4 .= Inf
        for v17 = 1:v7
            for v18 = 1:v8
                if !isequal(v0[v18,v17],Inf)
                    for v19 = 1:v10
                        v4[v19,v17] <<min>>= (v0[v18,v17] + v1[v19,v18])
                    end
                end
            end
        end
        for v20 = 1:v15
            for v21 = 1:v16
                v0[v21,v20] <<min>>= v4[v21,v20]
            end
        end
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v2,1)
        return v3,v5,v6,v0,v1
    end
end)

# block kernel 96
# arguments: ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_in_dense#32475 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#32528 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#32425_alt#32472, ##active#32425_in_dense#32475, #D_prev#32424, #changed#32528, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_db2ef5105bb44823a93caa1f1360c837(v0,v1,v2,v3,v4,v5)
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= true
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 97
# arguments: #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_in_dense#32475 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#32425_alt#32472, ##active#32425_in_dense#32475, #D_prev#32424, #active#32425, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
        v12 = 1
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_0232f7c0aa6f4b00ab5e1d374ca2fd40(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12,v15,v16,v17,v18)
        v5 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v5[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v20,v19],v1[v20,v19]),v1[v20,v19],Inf)
            end
        end
        for v21 = 1:v15
            for v22 = 1:v16
                if !isequal(v5[v22,v21],Inf)
                    v0[v22,v21] := v1[v22,v21]
                end
            end
        end
        v6 .= Inf
        for v23 = 1:v15
            for v24 = 1:v16
                if !isequal(v5[v24,v23],Inf)
                    for v25 = 1:v12
                        v6[v25,v23] <<min>>= (v5[v24,v23] + v2[v25,v24])
                    end
                end
            end
        end
        for v26 = 1:v17
            for v27 = 1:v18
                v1[v27,v26] <<min>>= v6[v27,v26]
            end
        end
        return v3,v4,v0,v5,v1,v2
    end
end)

# block kernel 98
# arguments: ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_in_dense#32475 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#32519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_in_dense#32475, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, #changed#32519, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_706f117c72ec4cad8f680a758ff8e824(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 99
# arguments: #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_in_dense#32475 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#32424_prev#32520, ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_in_dense#32475, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_d3ba01187b5d4c0d97d114af87b20cfc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                v10[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
            end
        end
        return v10,v1,v2,v3,v4,v0,v5,v6,v7,v8,v9
    end
end)

# block kernel 100
# arguments: #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_nnz#32478 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#32425_use_dense#32476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#32425_to_sparse#32477 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#32424_prev#32520, ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_to_sparse#32477, ##active#32425_use_dense#32476, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_2a47d6b3a73f42e8b2424d16a8944a98(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v25,v26)
        v9 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v9[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v28,v27],v1[v28,v27]),v1[v28,v27],Inf)
            end
        end
        v10 .= 0
        for v29 = 1:v25
            for v30 = 1:v26
                v10[] += !isequal(v9[v30,v29],Inf)
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > (0.1 * (finch_size(v9,0) * finch_size(v9,1))))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v3,v4,v5,v12,v11,v0,v6,v7,v9,v1,v8
    end
end)

# block kernel 101
# arguments: #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_use_dense#32476 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#32424_prev#32520, ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_use_dense#32476, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_1ad202697a1d4c00a94da0872ef4a6cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                if !isequal(v0[v26,v25],Inf)
                    v10[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
                end
            end
        end
        return v1,v2,v3,v10,v4,v5,v6,v7,v0,v8,v9
    end
end)

# block kernel 102
# arguments: #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#32424_prev#32520, ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_6c287b7bda9942148ae118beea0a423f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                if !isequal(ifelse(!isequal(v0[v25,v24],v1[v25,v24]),v1[v25,v24],Inf),Inf)
                    v9[v25,v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v25,v24],v1[v25,v24]),v1[v25,v24],Inf)
                end
            end
        end
        return v2,v3,v4,v9,v0,v5,v6,v7,v1,v8
    end
end)

# block kernel 103
# arguments: ##active#32425_stored#32479 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_use_dense#32476 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#32424_prev#32520, ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_use_dense#32476, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0dfc0b0512284b2ab6dc4902e866e6a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v1,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 104
# arguments: ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_use_dense#32476 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#32424_prev#32520, ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_use_dense#32476, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_9d907a05eeab4f35957fd1703c0df2b2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                v10[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 105
# arguments: ##active#32425_use_dense#32476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_in_dense#32475 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#32424_prev#32520, ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_in_dense#32475, ##active#32425_use_dense#32476, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7d723874659045638663a4e7b4bd0027(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v11,v0,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 106
# arguments: #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_in_dense#32475 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#32509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#32510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#32511 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#32424_prev#32520, ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_in_dense#32475, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, #push_pull_condition#32511, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_e1d8c39fb1684d3b8db3372554e6e412(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                if !isequal(v0[v29,v28],Inf)
                    v2[v29,v28] := v1[v29,v28]
                end
            end
        end
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v3,0),1)) * max(min(finch_size(v0,1),v4[]),1))
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v5,0)),1)) * max(v6[],1))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v11[] <= v12[])
        return v7,v4,v8,v9,v10,v2,v3,v6,v0,v13,v1,v5
    end
end)

# block kernel 107
# arguments: #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_in_dense#32475 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#37681 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#32424_prev#32520, ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_in_dense#32475, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_28d72cf02e02460d813fbcfcaa6635aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= Inf
        for v29 = 1:v13
            for v30 = 1:v15
                v12 .= Inf
                for v31 = 1:v14
                    v12[] <<min>>= (v0[v31,v29] + v1[v31,v30])
                end
                v11[v30,v29] <<min>>= v12[]
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v0,v9,v11,v10
    end
end)

# block kernel 108
# arguments: #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_in_dense#32475 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#32424_prev#32520, ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_in_dense#32475, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_5c4973a9fee944ff80476dbbeb6a6702(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],Inf)
                    for v30 = 1:v15
                        v11[v30,v28] <<min>>= (v0[v29,v28] + v1[v30,v29])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v1
    end
end)

# block kernel 109
# arguments: ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_in_dense#32475 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#32424_prev#32520, ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_in_dense#32475, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_39ad92bf40ca46a3bafc1e618961bcfc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        for v25 = 1:v11
            for v26 = 1:v12
                if !isequal(v0[v26,v25],Inf)
                    v2[v26,v25] := v1[v26,v25]
                end
            end
        end
        return v3,v4,v5,v0,v6,v2,v7,v8,v9,v1,v10
    end
end)

# block kernel 110
# arguments: ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#32425_alt#32472_stored#32513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_in_dense#32475 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#32516 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#32517 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#32518 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#32424_prev#32520, ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_in_dense#32475, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, #push_pull_condition#32518, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9c8b73469bb54a5985955ebfaf0c9e93(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v6,v7,v3,v0,v8,v9,v1,v5,v10,v14,v11,v4
    end
end)

# block kernel 111
# arguments: ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_in_dense#32475 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#37814 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#32424_prev#32520, ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_in_dense#32475, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_e73c697abd0a446dac143b6884cb5df4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= Inf
        for v29 = 1:v13
            for v30 = 1:v15
                v12 .= Inf
                for v31 = 1:v14
                    v12[] <<min>>= (v0[Finch.follow(v31),v29] + v1[v31,v30])
                end
                v11[v30,v29] <<min>>= v12[]
            end
        end
        return v2,v3,v4,v0,v5,v6,v1,v7,v8,v9,v11,v10
    end
end)

# block kernel 112
# arguments: ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_in_dense#32475 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#32424_prev#32520, ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_in_dense#32475, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_df16164cc16a4b8e875732c271dc44be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],Inf)
                    for v30 = 1:v15
                        v11[v30,v28] <<min>>= (v0[v29,v28] + v1[v30,v29])
                    end
                end
            end
        end
        return v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v1
    end
end)

# block kernel 113
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#32424 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#32424_prev#32520 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#32506_stored#32507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#32512_stored#32514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#32425_alt#32472 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_in_dense#32475 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#32506 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#32508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#32425 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#32424_changed#32523 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#32527 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#32519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#32506_stored#32507, ##G_T#32512_stored#32514, ##active#32425_alt#32472, ##active#32425_in_dense#32475, #D_prev#32424, #G_T#32506, #G_stored#32508, #active#32425, #changed#32519, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_33e54bbc361942229b76270ab49ad184(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v31 = 1:v17
            for v32 = 1:v18
                v0[v32,v31] <<min>>= v1[v32,v31]
            end
        end
        v12 .= false
        for v33 = 1:v19
            for v34 = 1:v20
                v12[] |= !isequal(v2[v34,v33],v3[v34,v33])
            end
        end
        v13 .= false
        for v35 = 1:v15
            for v36 = 1:v16
                v13[] |= !isequal(v0[v36,v35],v2[v36,v35])
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= Finch.or(v12[],v13[])
        return v4,v5,v6,v7,v2,v8,v9,v10,v14,v0,v11
    end
end)

# block kernel 114
# arguments: ##active#32425_in_dense#32475 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#32425_in_alt#32480 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#32425_in_alt#32480, D
# reuses kernel_51ebdf984f7d433d8683630f2425588a

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, fill(Bool(true), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, fill(Float64(Inf), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_32418, _condition_32419, _delta_32379, _start_32380, _init_arg_32383, _init_arg_32384, _D_bucket_32381, _ok_32393, _condition_32417, _bucket_32394, _remaining_32395, _condition_32403, _init_arg_32426, _init_arg_32427, _active_32420, _G_T_32481, _G_stored_32483, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _lo_32397, _hi_32398, _count_32396, _condition_32402, _D_bucket_prev_32382, _push_pull_cost_32484, _push_pull_cost_32485, _push_pull_condition_32486, _D_reached_32399, _short_circuit_32805, _init_arg_32437, _init_arg_32438, __active_32420_alt_32436, __active_32420_in_dense_32439, _push_pull_cost_32490, _push_pull_cost_32491, _push_pull_condition_32492, _short_circuit_33124, __active_32420_nnz_32442, __active_32420_use_dense_32440, __active_32420_to_sparse_32441, __active_32420_stored_32443, _push_pull_cost_32496, _push_pull_cost_32497, _push_pull_condition_32498, _short_circuit_33787, ___active_32420_alt_32436_stored_32500, _push_pull_cost_32503, _push_pull_cost_32504, _push_pull_condition_32505, _short_circuit_33950, __active_32420_in_alt_32444, _G_L_32387, _G_H_32390, _bucket_32404, _remaining_32405, _condition_32416, _lo_32407, _hi_32408, _count_32406, _condition_32415, _init_arg_32430, _init_arg_32431, _active_32421, _D_reached_32409, _init_arg_32446, _init_arg_32447, __active_32421_alt_32445, __active_32421_in_dense_32448, __active_32421_nnz_32451, __active_32421_use_dense_32449, __active_32421_to_sparse_32450, __active_32421_stored_32452, __active_32421_in_alt_32453, __D_bucket_32381_prev_32422, _init_arg_32432, _init_arg_32433, _active_32423, _D_reached_heavy_32412, _init_arg_32428, _init_arg_32429, _init_arg_32464, _init_arg_32465, __active_32423_alt_32463, __active_32423_in_dense_32466, _init_arg_32455, _init_arg_32456, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32421_nnz_32460, __active_32421_use_dense_32458, __active_32421_to_sparse_32459, __active_32421_stored_32461, __active_32421_in_alt_32462, __active_32423_nnz_32469, __active_32423_use_dense_32467, __active_32423_to_sparse_32468, __active_32423_stored_32470, __active_32423_in_alt_32471, _changed_32537, _D_prev_32424, _init_arg_32434, _init_arg_32435, _active_32425, D_new, _init_arg_32473, _init_arg_32474, __active_32425_alt_32472, __active_32425_in_dense_32475, _changed_32528, _G_T_32506, _G_stored_32508, __G_T_32506_stored_32507, __G_T_32512_stored_32514, _changed_32519, __D_prev_32424_prev_32520, __active_32425_nnz_32478, __active_32425_use_dense_32476, __active_32425_to_sparse_32477, __active_32425_stored_32479, _push_pull_cost_32509, _push_pull_cost_32510, _push_pull_condition_32511, _short_circuit_37681, ___active_32425_alt_32472_stored_32513, _push_pull_cost_32516, _push_pull_cost_32517, _push_pull_condition_32518, _short_circuit_37814, __D_prev_32424_changed_32523, _D_changed_32527, __active_32425_in_alt_32480
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_32418 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_32419 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_32419, D, G, ) = kernel_409c7afab1ee4f419de2b0be577b5309(S, G, D, _ok_32418, _condition_32419, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_32418 = glam_release!(_ok_32418, glam_args)
    if _condition_32419[]
        _condition_32419 = glam_release!(_condition_32419, glam_args)
        _delta_32379 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_32380 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_32383 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _init_arg_32384 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        (_delta_32379, _init_arg_32383, _init_arg_32384, _start_32380, D, G, ) = kernel_14766a7b0e9a4f07b25a876c555dd268(D, G, _delta_32379, _start_32380, _init_arg_32383, _init_arg_32384, finch_size(D, 0), finch_size(D, 1))
        _D_bucket_32381 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_32383[]) * Int(_init_arg_32384[]))), Int(_init_arg_32384[])), Int(_init_arg_32383[])))
        _init_arg_32383 = glam_release!(_init_arg_32383, glam_args)
        _init_arg_32384 = glam_release!(_init_arg_32384, glam_args)
        _ok_32393 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_32417 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_32381, _condition_32417, _delta_32379, _start_32380, D, G, ) = kernel_8349072688e745c0a48b640cecab7287(G, _delta_32379, _D_bucket_32381, _start_32380, D, _ok_32393, _condition_32417, finch_size(G, 0), finch_size(G, 1))
        _ok_32393 = glam_release!(_ok_32393, glam_args)
        if _condition_32417[]
            _condition_32417 = glam_release!(_condition_32417, glam_args)
            _bucket_32394 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_32395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_32403 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_32426 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_32427 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_bucket_32394, _condition_32403, _delta_32379, _init_arg_32426, _init_arg_32427, _start_32380, D, G, ) = kernel_b3052e7379e844869e50f1ae2bdeeee2(_D_bucket_32381, _delta_32379, _start_32380, D, G, _bucket_32394, _remaining_32395, _condition_32403, _init_arg_32426, _init_arg_32427)
            _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
            _remaining_32395 = glam_release!(_remaining_32395, glam_args)
            _active_32420 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_32426[]) * Int(_init_arg_32427[]))), Int(_init_arg_32427[])), Int(_init_arg_32426[])))
            _init_arg_32426 = glam_release!(_init_arg_32426, glam_args)
            _init_arg_32427 = glam_release!(_init_arg_32427, glam_args)
            _G_T_32481 = glam_transpose(G, (1, 0,))
            _G_stored_32483 = glam_dimension_size(G, 1)
            __G_T_32481_stored_32482 = glam_dimension_size(_G_T_32481, 1)
            __G_T_32487_stored_32488 = glam_dimension_size(_G_T_32481, 1)
            __G_T_32493_stored_32494 = glam_dimension_size(_G_T_32481, 1)
            __G_T_32499_stored_32501 = glam_dimension_size(_G_T_32481, 1)
            while _condition_32403[]
                _condition_32403 = glam_release!(_condition_32403, glam_args)
                _lo_32397 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_32398 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_32381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_32396 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_32402 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _D_bucket_32381, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _condition_32402, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_0da6653c34f244758e9c143681761952(_start_32380, _bucket_32394, _delta_32379, D, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _G_T_32481, _G_stored_32483, _active_32420, G, _lo_32397, _hi_32398, _D_bucket_32381, _count_32396, _condition_32402, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1))
                _count_32396 = glam_release!(_count_32396, glam_args)
                while _condition_32402[]
                    _condition_32402 = glam_release!(_condition_32402, glam_args)
                    _D_bucket_prev_32382 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), ))
                    _push_pull_cost_32484 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_32485 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_32486 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _push_pull_condition_32486, _start_32380, D, G, ) = kernel_c56bcd341b7d47d3910ac5c7e7b12a75(_D_bucket_32381, _G_T_32481, __G_T_32481_stored_32482, G, _G_stored_32483, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, _D_bucket_prev_32382, _push_pull_cost_32484, _push_pull_cost_32485, _push_pull_condition_32486, finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1))
                    _push_pull_cost_32484 = glam_release!(_push_pull_cost_32484, glam_args)
                    _push_pull_cost_32485 = glam_release!(_push_pull_cost_32485, glam_args)
                    if _push_pull_condition_32486[]
                        _push_pull_condition_32486 = glam_release!(_push_pull_condition_32486, glam_args)
                        _D_reached_32399 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_32381, 0), finch_size(_G_T_32481, 0), ))
                        _short_circuit_32805 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _D_bucket_prev_32382, _D_reached_32399, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_f01ae5d6836f4169ba26c2e79f101807(_D_bucket_32381, _G_T_32481, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _D_bucket_prev_32382, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, _D_reached_32399, _short_circuit_32805, finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), finch_size(_G_T_32481, 0))
                        _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                        _short_circuit_32805 = glam_release!(_short_circuit_32805, glam_args)
                    else
                        _push_pull_condition_32486 = glam_release!(_push_pull_condition_32486, glam_args)
                        _D_reached_32399 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_32381, 0), finch_size(G, 1), ))
                        (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _D_bucket_prev_32382, _D_reached_32399, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_e5196b0f89a34cac9f9fded0c4d6fd84(_D_bucket_32381, G, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, _D_reached_32399, finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), finch_size(G, 1))
                        _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                    end
                    _D_bucket_32381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_32396 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_32402 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_32437 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_32438 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _condition_32402, _delta_32379, _hi_32398, _init_arg_32437, _init_arg_32438, _lo_32397, _start_32380, D, G, ) = kernel_917f2a6f7e6449edb10ff73e37ee327e(D, _D_reached_32399, _lo_32397, _hi_32398, _D_bucket_prev_32382, _active_32420, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _G_T_32481, _G_stored_32483, _bucket_32394, _delta_32379, _start_32380, G, _D_bucket_32381, _count_32396, _condition_32402, _init_arg_32437, _init_arg_32438, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_32399, 0), finch_size(_D_reached_32399, 1), finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1))
                    _D_reached_32399 = glam_release!(_D_reached_32399, glam_args)
                    _count_32396 = glam_release!(_count_32396, glam_args)
                    __active_32420_alt_32436 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_32437[]) * Int(_init_arg_32438[]))), Int(_init_arg_32438[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_32437[]) + 1)), zeros(Bool, Int(_init_arg_32437[]) * Int(_init_arg_32438[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_32437[])))
                    _init_arg_32437 = glam_release!(_init_arg_32437, glam_args)
                    _init_arg_32438 = glam_release!(_init_arg_32438, glam_args)
                    __active_32420_in_dense_32439 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _condition_32402, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_cb8d8cb7fac64835893d96bf1677029a(__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _condition_32402, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, __active_32420_in_dense_32439)
                    while _condition_32402[]
                        _condition_32402 = glam_release!(_condition_32402, glam_args)
                        _active_32420 = glam_release!(_active_32420, glam_args)
                        _active_32420 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                        _push_pull_cost_32490 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_32491 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_32492 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _push_pull_condition_32492, _start_32380, D, G, ) = kernel_2cb8eef0cfa644edb6f8b45fb4ffa7bd(_D_bucket_prev_32382, _D_bucket_32381, _G_T_32481, __G_T_32487_stored_32488, G, _G_stored_32483, __G_T_32481_stored_32482, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, _active_32420, _push_pull_cost_32490, _push_pull_cost_32491, _push_pull_condition_32492, finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), finch_size(_active_32420, 0), finch_size(_active_32420, 1))
                        _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                        _push_pull_cost_32490 = glam_release!(_push_pull_cost_32490, glam_args)
                        _push_pull_cost_32491 = glam_release!(_push_pull_cost_32491, glam_args)
                        if _push_pull_condition_32492[]
                            _push_pull_condition_32492 = glam_release!(_push_pull_condition_32492, glam_args)
                            _D_reached_32399 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_32420, 0), finch_size(_G_T_32481, 0), ))
                            _short_circuit_33124 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_prev_32382, _D_reached_32399, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_1e8055f116434df29d851e1fc4144dc8(_active_32420, _G_T_32481, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_prev_32382, _G_stored_32483, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, _D_reached_32399, _short_circuit_33124, finch_size(_active_32420, 0), finch_size(_active_32420, 1), finch_size(_G_T_32481, 0))
                            _short_circuit_33124 = glam_release!(_short_circuit_33124, glam_args)
                        else
                            _push_pull_condition_32492 = glam_release!(_push_pull_condition_32492, glam_args)
                            _D_reached_32399 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_32420, 0), finch_size(G, 1), ))
                            (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_prev_32382, _D_reached_32399, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_249e4318bc224390926eba87d3f8c26f(_active_32420, G, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, _D_reached_32399, finch_size(_active_32420, 0), finch_size(_active_32420, 1), finch_size(G, 1))
                        end
                        _D_bucket_32381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _count_32396 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_32402 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _condition_32402, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_cad9db5a583c4783ab178d2133ffe3e5(D, _D_reached_32399, _lo_32397, _hi_32398, _D_bucket_prev_32382, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _start_32380, G, _D_bucket_32381, _count_32396, _condition_32402, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_32399, 0), finch_size(_D_reached_32399, 1), finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1))
                        _D_reached_32399 = glam_release!(_D_reached_32399, glam_args)
                        _count_32396 = glam_release!(_count_32396, glam_args)
                        while _condition_32402[]
                            _condition_32402 = glam_release!(_condition_32402, glam_args)
                            if __active_32420_in_dense_32439[]
                                __active_32420_in_dense_32439 = glam_release!(__active_32420_in_dense_32439, glam_args)
                                _active_32420 = glam_release!(_active_32420, glam_args)
                                _active_32420 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                                __active_32420_nnz_32442 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_32420_use_dense_32440 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_32420_to_sparse_32441 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_to_sparse_32441, __active_32420_use_dense_32440, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_b959f5e2d13a44fb9f1712d754f6a79f(_D_bucket_prev_32382, _D_bucket_32381, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, _G_T_32481, _G_stored_32483, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, _active_32420, __active_32420_nnz_32442, __active_32420_use_dense_32440, __active_32420_to_sparse_32441, finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), finch_size(_active_32420, 0), finch_size(_active_32420, 1))
                                __active_32420_nnz_32442 = glam_release!(__active_32420_nnz_32442, glam_args)
                                if __active_32420_to_sparse_32441[]
                                    __active_32420_to_sparse_32441 = glam_release!(__active_32420_to_sparse_32441, glam_args)
                                    __active_32420_alt_32436 = glam_release!(__active_32420_alt_32436, glam_args)
                                    __active_32420_alt_32436 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_32420, 0), finch_size(_active_32420, 1), ))
                                    (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_use_dense_32440, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_390551b83c20407faff887fb6ff564a3(_active_32420, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_use_dense_32440, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, __active_32420_alt_32436, finch_size(_active_32420, 0), finch_size(_active_32420, 1))
                                else
                                    __active_32420_to_sparse_32441 = glam_release!(__active_32420_to_sparse_32441, glam_args)
                                end
                            else
                                __active_32420_in_dense_32439 = glam_release!(__active_32420_in_dense_32439, glam_args)
                                __active_32420_alt_32436 = glam_release!(__active_32420_alt_32436, glam_args)
                                __active_32420_alt_32436 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                                (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_ccd5ecd779c34eb79ad1c8427962f121(_D_bucket_prev_32382, _D_bucket_32381, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, __active_32420_alt_32436, finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1))
                                __active_32420_stored_32443 = glam_dimension_size(__active_32420_alt_32436, 1)
                                __active_32420_use_dense_32440 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_use_dense_32440, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_9737b2771c5c48b5ac1666cf07b999ad(__active_32420_stored_32443, __active_32420_alt_32436, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, __active_32420_use_dense_32440)
                                __active_32420_stored_32443 = glam_release!(__active_32420_stored_32443, glam_args)
                                if __active_32420_use_dense_32440[]
                                    _active_32420 = glam_release!(_active_32420, glam_args)
                                    _active_32420 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_32420_alt_32436, 0), finch_size(__active_32420_alt_32436, 1), ))
                                    (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_use_dense_32440, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_568560ab5357463d885a84ce0e1a5c78(__active_32420_alt_32436, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_use_dense_32440, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, _active_32420, finch_size(__active_32420_alt_32436, 0), finch_size(__active_32420_alt_32436, 1))
                                end
                            end
                            __active_32420_in_dense_32439 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, __active_32420_use_dense_32440, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_302297bf49284c56921cba89dad11194(__active_32420_use_dense_32440, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, __active_32420_in_dense_32439)
                            if __active_32420_use_dense_32440[]
                                __active_32420_use_dense_32440 = glam_release!(__active_32420_use_dense_32440, glam_args)
                                _push_pull_cost_32496 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_cost_32497 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_condition_32498 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _push_pull_condition_32498, _start_32380, D, G, ) = kernel_159de5c7c1694f1b99b63022d4454b54(_active_32420, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, __G_T_32493_stored_32494, G, _G_stored_32483, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, _push_pull_cost_32496, _push_pull_cost_32497, _push_pull_condition_32498, finch_size(_active_32420, 0), finch_size(_active_32420, 1))
                                _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                                _push_pull_cost_32496 = glam_release!(_push_pull_cost_32496, glam_args)
                                _push_pull_cost_32497 = glam_release!(_push_pull_cost_32497, glam_args)
                                if _push_pull_condition_32498[]
                                    _push_pull_condition_32498 = glam_release!(_push_pull_condition_32498, glam_args)
                                    _D_reached_32399 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_32420, 0), finch_size(_G_T_32481, 0), ))
                                    _short_circuit_33787 = Finch.ShortCircuitScalar{Inf, Float64}()
                                    (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_prev_32382, _D_reached_32399, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_1e8055f116434df29d851e1fc4144dc8(_active_32420, _G_T_32481, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_prev_32382, _G_stored_32483, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, _D_reached_32399, _short_circuit_33787, finch_size(_active_32420, 0), finch_size(_active_32420, 1), finch_size(_G_T_32481, 0))
                                    _short_circuit_33787 = glam_release!(_short_circuit_33787, glam_args)
                                else
                                    _push_pull_condition_32498 = glam_release!(_push_pull_condition_32498, glam_args)
                                    _D_reached_32399 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_32420, 0), finch_size(G, 1), ))
                                    (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_prev_32382, _D_reached_32399, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_249e4318bc224390926eba87d3f8c26f(_active_32420, G, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, _D_reached_32399, finch_size(_active_32420, 0), finch_size(_active_32420, 1), finch_size(G, 1))
                                end
                            else
                                __active_32420_use_dense_32440 = glam_release!(__active_32420_use_dense_32440, glam_args)
                                (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_91cb5c13167645cca10cff15fc4fc008(__active_32420_alt_32436, _D_bucket_32381, _D_bucket_prev_32382, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_in_dense_32439, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, finch_size(__active_32420_alt_32436, 0), finch_size(__active_32420_alt_32436, 1))
                                _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                                ___active_32420_alt_32436_stored_32500 = glam_dimension_size(__active_32420_alt_32436, 1)
                                _push_pull_cost_32503 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_cost_32504 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_condition_32505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _push_pull_condition_32505, _start_32380, D, G, ) = kernel_43565dfc7a4b4c48a33b539f67991af1(__active_32420_alt_32436, _G_T_32481, ___active_32420_alt_32436_stored_32500, __G_T_32499_stored_32501, G, _G_stored_32483, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __active_32420_in_dense_32439, _D_bucket_prev_32382, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, _push_pull_cost_32503, _push_pull_cost_32504, _push_pull_condition_32505)
                                ___active_32420_alt_32436_stored_32500 = glam_release!(___active_32420_alt_32436_stored_32500, glam_args)
                                _push_pull_cost_32503 = glam_release!(_push_pull_cost_32503, glam_args)
                                _push_pull_cost_32504 = glam_release!(_push_pull_cost_32504, glam_args)
                                if _push_pull_condition_32505[]
                                    _push_pull_condition_32505 = glam_release!(_push_pull_condition_32505, glam_args)
                                    _D_reached_32399 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_32420_alt_32436, 0), finch_size(_G_T_32481, 0), ))
                                    _short_circuit_33950 = Finch.ShortCircuitScalar{Inf, Float64}()
                                    (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_prev_32382, _D_reached_32399, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_200efbf7f36e47dcbf3916b561e9eeb0(__active_32420_alt_32436, _G_T_32481, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_in_dense_32439, _D_bucket_prev_32382, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, _D_reached_32399, _short_circuit_33950, finch_size(__active_32420_alt_32436, 0), finch_size(__active_32420_alt_32436, 1), finch_size(_G_T_32481, 0))
                                    _short_circuit_33950 = glam_release!(_short_circuit_33950, glam_args)
                                else
                                    _push_pull_condition_32505 = glam_release!(_push_pull_condition_32505, glam_args)
                                    _D_reached_32399 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_32420_alt_32436, 0), finch_size(G, 1), ))
                                    (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_prev_32382, _D_reached_32399, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_bd505d365b374a03bc0a99a842239814(__active_32420_alt_32436, G, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_in_dense_32439, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, _D_reached_32399, finch_size(__active_32420_alt_32436, 0), finch_size(__active_32420_alt_32436, 1), finch_size(G, 1))
                                end
                            end
                            _D_bucket_32381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_32396 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_32402 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _D_bucket_32381, _D_bucket_prev_32382, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _condition_32402, _delta_32379, _hi_32398, _lo_32397, _start_32380, D, G, ) = kernel_cad9db5a583c4783ab178d2133ffe3e5(D, _D_reached_32399, _lo_32397, _hi_32398, _D_bucket_prev_32382, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_dense_32439, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _start_32380, G, _D_bucket_32381, _count_32396, _condition_32402, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_32399, 0), finch_size(_D_reached_32399, 1), finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1))
                            _D_reached_32399 = glam_release!(_D_reached_32399, glam_args)
                            _count_32396 = glam_release!(_count_32396, glam_args)
                        end
                        _condition_32402 = glam_release!(_condition_32402, glam_args)
                        break
                    end
                    _condition_32402 = glam_release!(_condition_32402, glam_args)
                    __active_32420_in_alt_32444 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, __active_32420_in_alt_32444, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _start_32380, D, G, ) = kernel_3ee0597c057944b89b0138da95586b79(__active_32420_in_dense_32439, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, __active_32420_alt_32436, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _start_32380, D, G, __active_32420_in_alt_32444)
                    __active_32420_in_dense_32439 = glam_release!(__active_32420_in_dense_32439, glam_args)
                    _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                    _D_bucket_prev_32382 = glam_release!(_D_bucket_prev_32382, glam_args)
                    _hi_32398 = glam_release!(_hi_32398, glam_args)
                    _lo_32397 = glam_release!(_lo_32397, glam_args)
                    if __active_32420_in_alt_32444[]
                        __active_32420_in_alt_32444 = glam_release!(__active_32420_in_alt_32444, glam_args)
                        _active_32420 = glam_release!(_active_32420, glam_args)
                        _active_32420 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_32420_alt_32436, 0), finch_size(__active_32420_alt_32436, 1), ))
                        (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _delta_32379, _start_32380, D, G, ) = kernel_c3cc6f05bbe346638c128126b8a935fc(__active_32420_alt_32436, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _G_T_32481, _G_stored_32483, _bucket_32394, _delta_32379, _start_32380, D, G, _active_32420, finch_size(__active_32420_alt_32436, 0), finch_size(__active_32420_alt_32436, 1))
                        __active_32420_alt_32436 = glam_release!(__active_32420_alt_32436, glam_args)
                    else
                        __active_32420_in_alt_32444 = glam_release!(__active_32420_in_alt_32444, glam_args)
                        __active_32420_alt_32436 = glam_release!(__active_32420_alt_32436, glam_args)
                    end
                    break
                end
                _condition_32402 = glam_release!(_condition_32402, glam_args)
                _remaining_32395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_32403 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _G_T_32481, _G_stored_32483, _active_32420, _bucket_32394, _condition_32403, _delta_32379, _start_32380, D, G, ) = kernel_0956d51cf16f4ae7ae3140c41bc27279(_bucket_32394, D, _start_32380, _delta_32379, __G_T_32481_stored_32482, __G_T_32487_stored_32488, __G_T_32493_stored_32494, __G_T_32499_stored_32501, _G_T_32481, _G_stored_32483, _active_32420, G, _remaining_32395, _condition_32403, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                _hi_32398 = glam_release!(_hi_32398, glam_args)
                _lo_32397 = glam_release!(_lo_32397, glam_args)
                _remaining_32395 = glam_release!(_remaining_32395, glam_args)
            end
            _condition_32403 = glam_release!(_condition_32403, glam_args)
            __G_T_32481_stored_32482 = glam_release!(__G_T_32481_stored_32482, glam_args)
            __G_T_32487_stored_32488 = glam_release!(__G_T_32487_stored_32488, glam_args)
            __G_T_32493_stored_32494 = glam_release!(__G_T_32493_stored_32494, glam_args)
            __G_T_32499_stored_32501 = glam_release!(__G_T_32499_stored_32501, glam_args)
            _G_T_32481 = glam_release!(_G_T_32481, glam_args)
            _G_stored_32483 = glam_release!(_G_stored_32483, glam_args)
            _active_32420 = glam_release!(_active_32420, glam_args)
            _bucket_32394 = glam_release!(_bucket_32394, glam_args)
            _delta_32379 = glam_release!(_delta_32379, glam_args)
            _start_32380 = glam_release!(_start_32380, glam_args)
        else
            _condition_32417 = glam_release!(_condition_32417, glam_args)
            _G_L_32387 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_32390 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_32404 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_32405 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_32416 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_32390, _G_L_32387, _bucket_32404, _condition_32416, _delta_32379, _start_32380, D, ) = kernel_613dfca938784def89002218b759f794(_delta_32379, G, _start_32380, D, _G_L_32387, _G_H_32390, _bucket_32404, _remaining_32405, _condition_32416, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
            _remaining_32405 = glam_release!(_remaining_32405, glam_args)
            while _condition_32416[]
                _condition_32416 = glam_release!(_condition_32416, glam_args)
                _lo_32407 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_32408 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_32381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_32406 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_32415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_32381, _G_H_32390, _G_L_32387, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_f392e09281944353a23cc250a3b7c7eb(_start_32380, _bucket_32404, _delta_32379, D, _G_H_32390, _G_L_32387, _lo_32407, _hi_32408, _D_bucket_32381, _count_32406, _condition_32415, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1))
                _count_32406 = glam_release!(_count_32406, glam_args)
                while _condition_32415[]
                    _condition_32415 = glam_release!(_condition_32415, glam_args)
                    _D_bucket_prev_32382 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), ))
                    _init_arg_32430 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_32431 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _bucket_32404, _delta_32379, _hi_32408, _init_arg_32430, _init_arg_32431, _lo_32407, _start_32380, D, ) = kernel_59a557ca8d1d4cef89af8d432e3a07c0(_D_bucket_32381, _G_H_32390, _G_L_32387, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _D_bucket_prev_32382, _init_arg_32430, _init_arg_32431, finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1))
                    _active_32421 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_32430[]) * Int(_init_arg_32431[]))), Int(_init_arg_32431[])), Int(_init_arg_32430[])))
                    _init_arg_32430 = glam_release!(_init_arg_32430, glam_args)
                    _init_arg_32431 = glam_release!(_init_arg_32431, glam_args)
                    _D_reached_32409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), ))
                    _count_32406 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_32415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_32446 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_32447 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _init_arg_32446, _init_arg_32447, _lo_32407, _start_32380, D, ) = kernel_ba9cd47b93ac4af5bd6b772700cf3f43(_D_bucket_32381, _G_L_32387, D, _lo_32407, _hi_32408, _D_bucket_prev_32382, _active_32421, _G_H_32390, _bucket_32404, _delta_32379, _start_32380, _D_reached_32409, _count_32406, _condition_32415, _init_arg_32446, _init_arg_32447, finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), finch_size(_G_L_32387, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_32409, 0), finch_size(_D_reached_32409, 1))
                    _D_reached_32409 = glam_release!(_D_reached_32409, glam_args)
                    _active_32421 = glam_release!(_active_32421, glam_args)
                    _count_32406 = glam_release!(_count_32406, glam_args)
                    __active_32421_alt_32445 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_32446[]) * Int(_init_arg_32447[]))), Int(_init_arg_32447[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_32446[]) + 1)), zeros(Bool, Int(_init_arg_32446[]) * Int(_init_arg_32447[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_32446[])))
                    _init_arg_32446 = glam_release!(_init_arg_32446, glam_args)
                    _init_arg_32447 = glam_release!(_init_arg_32447, glam_args)
                    __active_32421_in_dense_32448 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_32421_alt_32445, __active_32421_in_dense_32448, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_3e23e2b46514480982305c2973e20b3f(__active_32421_alt_32445, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_in_dense_32448)
                    while _condition_32415[]
                        _condition_32415 = glam_release!(_condition_32415, glam_args)
                        _active_32421 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                        _D_reached_32409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                        _count_32406 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_32415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_32421_alt_32445, __active_32421_in_dense_32448, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_45dfba06aff54cd7b796bcbac869f36a(_D_bucket_prev_32382, _D_bucket_32381, _G_L_32387, D, _lo_32407, _hi_32408, __active_32421_alt_32445, __active_32421_in_dense_32448, _G_H_32390, _bucket_32404, _delta_32379, _start_32380, _active_32421, _D_reached_32409, _count_32406, _condition_32415, finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), finch_size(_G_L_32387, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_32421, 0), finch_size(_active_32421, 1), finch_size(_D_reached_32409, 0), finch_size(_D_reached_32409, 1))
                        _D_reached_32409 = glam_release!(_D_reached_32409, glam_args)
                        _count_32406 = glam_release!(_count_32406, glam_args)
                        while _condition_32415[]
                            _condition_32415 = glam_release!(_condition_32415, glam_args)
                            if __active_32421_in_dense_32448[]
                                __active_32421_in_dense_32448 = glam_release!(__active_32421_in_dense_32448, glam_args)
                                _active_32421 = glam_release!(_active_32421, glam_args)
                                _active_32421 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                                __active_32421_nnz_32451 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_32421_use_dense_32449 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_32421_to_sparse_32450 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_32421_alt_32445, __active_32421_to_sparse_32450, __active_32421_use_dense_32449, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_74dd775463544ab39602ea0f4f3b4815(_D_bucket_prev_32382, _D_bucket_32381, __active_32421_alt_32445, _G_H_32390, _G_L_32387, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _active_32421, __active_32421_nnz_32451, __active_32421_use_dense_32449, __active_32421_to_sparse_32450, finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), finch_size(_active_32421, 0), finch_size(_active_32421, 1))
                                __active_32421_nnz_32451 = glam_release!(__active_32421_nnz_32451, glam_args)
                                if __active_32421_to_sparse_32450[]
                                    __active_32421_to_sparse_32450 = glam_release!(__active_32421_to_sparse_32450, glam_args)
                                    __active_32421_alt_32445 = glam_release!(__active_32421_alt_32445, glam_args)
                                    __active_32421_alt_32445 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_32421, 0), finch_size(_active_32421, 1), ))
                                    (__active_32421_alt_32445, __active_32421_use_dense_32449, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_93123422dda548e78e143917523c9614(_active_32421, __active_32421_use_dense_32449, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_alt_32445, finch_size(_active_32421, 0), finch_size(_active_32421, 1))
                                else
                                    __active_32421_to_sparse_32450 = glam_release!(__active_32421_to_sparse_32450, glam_args)
                                end
                            else
                                __active_32421_in_dense_32448 = glam_release!(__active_32421_in_dense_32448, glam_args)
                                __active_32421_alt_32445 = glam_release!(__active_32421_alt_32445, glam_args)
                                __active_32421_alt_32445 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                                (__active_32421_alt_32445, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_32d22e19591f4244a6eb1631c6957ca0(_D_bucket_prev_32382, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_alt_32445, finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1))
                                __active_32421_stored_32452 = glam_dimension_size(__active_32421_alt_32445, 1)
                                __active_32421_use_dense_32449 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_32421_alt_32445, __active_32421_use_dense_32449, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_dad3e8b247d64844b85d4117faa93b78(__active_32421_stored_32452, __active_32421_alt_32445, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_use_dense_32449)
                                __active_32421_stored_32452 = glam_release!(__active_32421_stored_32452, glam_args)
                                if __active_32421_use_dense_32449[]
                                    _active_32421 = glam_release!(_active_32421, glam_args)
                                    _active_32421 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_32421_alt_32445, 0), finch_size(__active_32421_alt_32445, 1), ))
                                    (__active_32421_alt_32445, __active_32421_use_dense_32449, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_8e03661645184343a55c23206816b87b(__active_32421_alt_32445, __active_32421_use_dense_32449, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _active_32421, finch_size(__active_32421_alt_32445, 0), finch_size(__active_32421_alt_32445, 1))
                                end
                            end
                            __active_32421_in_dense_32448 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_32421_alt_32445, __active_32421_in_dense_32448, __active_32421_use_dense_32449, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_3d51620d49f64a05b88b455efc105999(__active_32421_use_dense_32449, __active_32421_alt_32445, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_in_dense_32448)
                            if __active_32421_use_dense_32449[]
                                __active_32421_use_dense_32449 = glam_release!(__active_32421_use_dense_32449, glam_args)
                                _D_reached_32409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_32421, 0), finch_size(_G_L_32387, 1), ))
                                (__active_32421_alt_32445, __active_32421_in_dense_32448, _D_bucket_prev_32382, _D_reached_32409, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_2feff46d4af84b31b55efb970e4ebcbf(_active_32421, _D_bucket_32381, _D_bucket_prev_32382, _G_L_32387, __active_32421_alt_32445, __active_32421_in_dense_32448, _G_H_32390, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _D_reached_32409, finch_size(_active_32421, 0), finch_size(_active_32421, 1), finch_size(_G_L_32387, 1))
                                _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                            else
                                __active_32421_use_dense_32449 = glam_release!(__active_32421_use_dense_32449, glam_args)
                                _D_reached_32409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_32421_alt_32445, 0), finch_size(_G_L_32387, 1), ))
                                (__active_32421_alt_32445, __active_32421_in_dense_32448, _D_bucket_prev_32382, _D_reached_32409, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_12bb0c240e5b48c3a048bce1bf348c9e(__active_32421_alt_32445, _D_bucket_32381, _D_bucket_prev_32382, _G_L_32387, __active_32421_in_dense_32448, _G_H_32390, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _D_reached_32409, finch_size(__active_32421_alt_32445, 0), finch_size(__active_32421_alt_32445, 1), finch_size(_G_L_32387, 1))
                                _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                            end
                            _D_bucket_32381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_32406 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_32415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_32421_alt_32445, __active_32421_in_dense_32448, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_07b451fbc74f4c4c818381ef13bca493(D, _D_reached_32409, _lo_32407, _hi_32408, _D_bucket_prev_32382, __active_32421_alt_32445, __active_32421_in_dense_32448, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _start_32380, _D_bucket_32381, _count_32406, _condition_32415, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_32409, 0), finch_size(_D_reached_32409, 1), finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1))
                            _D_reached_32409 = glam_release!(_D_reached_32409, glam_args)
                            _count_32406 = glam_release!(_count_32406, glam_args)
                        end
                        _condition_32415 = glam_release!(_condition_32415, glam_args)
                        break
                    end
                    _condition_32415 = glam_release!(_condition_32415, glam_args)
                    __active_32421_in_alt_32453 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_32421_in_alt_32453, _G_H_32390, _G_L_32387, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_de752c1fcb6a45b7874b4bf953cee1e2(__active_32421_in_dense_32448, _G_H_32390, _G_L_32387, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_in_alt_32453)
                    __active_32421_alt_32445 = glam_release!(__active_32421_alt_32445, glam_args)
                    __active_32421_in_dense_32448 = glam_release!(__active_32421_in_dense_32448, glam_args)
                    _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                    _D_bucket_prev_32382 = glam_release!(_D_bucket_prev_32382, glam_args)
                    _active_32421 = glam_release!(_active_32421, glam_args)
                    if __active_32421_in_alt_32453[]
                        __active_32421_in_alt_32453 = glam_release!(__active_32421_in_alt_32453, glam_args)
                    else
                        __active_32421_in_alt_32453 = glam_release!(__active_32421_in_alt_32453, glam_args)
                    end
                    break
                end
                _condition_32415 = glam_release!(_condition_32415, glam_args)
                _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                _D_bucket_32381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_32381_prev_32422 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _init_arg_32432 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_32433 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_32381_prev_32422, _D_bucket_32381, _G_H_32390, _G_L_32387, _bucket_32404, _delta_32379, _init_arg_32432, _init_arg_32433, _start_32380, D, ) = kernel_8f7c7cd0bef14e6eabd8c8ec3923e414(D, _lo_32407, _hi_32408, _G_H_32390, _G_L_32387, _bucket_32404, _delta_32379, _start_32380, _D_bucket_32381, __D_bucket_32381_prev_32422, _init_arg_32432, _init_arg_32433, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1))
                _hi_32408 = glam_release!(_hi_32408, glam_args)
                _lo_32407 = glam_release!(_lo_32407, glam_args)
                _active_32423 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_32432[]) * Int(_init_arg_32433[]))), Int(_init_arg_32433[])), Int(_init_arg_32432[])))
                _init_arg_32432 = glam_release!(_init_arg_32432, glam_args)
                _init_arg_32433 = glam_release!(_init_arg_32433, glam_args)
                _D_reached_heavy_32412 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_32381, 0), finch_size(_G_H_32390, 1), ))
                _remaining_32405 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_32416 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_32428 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_32429 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_32381_prev_32422, _G_H_32390, _G_L_32387, _active_32423, _bucket_32404, _condition_32416, _delta_32379, _init_arg_32428, _init_arg_32429, _start_32380, D, ) = kernel_7a2b83371eb947f49cd1ed89202d934e(_D_bucket_32381, _G_H_32390, D, _bucket_32404, _start_32380, _delta_32379, __D_bucket_32381_prev_32422, _G_L_32387, _active_32423, _D_reached_heavy_32412, _remaining_32405, _condition_32416, _init_arg_32428, _init_arg_32429, finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), finch_size(_G_H_32390, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_32412, 0), finch_size(_D_reached_heavy_32412, 1))
                _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                _D_reached_heavy_32412 = glam_release!(_D_reached_heavy_32412, glam_args)
                _remaining_32405 = glam_release!(_remaining_32405, glam_args)
                _active_32421 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_32428[]) * Int(_init_arg_32429[]))), Int(_init_arg_32429[])), Int(_init_arg_32428[])))
                _init_arg_32428 = glam_release!(_init_arg_32428, glam_args)
                _init_arg_32429 = glam_release!(_init_arg_32429, glam_args)
                _init_arg_32464 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_32465 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_32381_prev_32422, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _condition_32416, _delta_32379, _init_arg_32464, _init_arg_32465, _start_32380, D, ) = kernel_1f6bf910cafe4251bb8aa03c3c82cf2c(_active_32423, __D_bucket_32381_prev_32422, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _condition_32416, _delta_32379, _start_32380, D, _init_arg_32464, _init_arg_32465)
                _active_32423 = glam_release!(_active_32423, glam_args)
                __active_32423_alt_32463 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_32464[]) * Int(_init_arg_32465[]))), Int(_init_arg_32465[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_32464[]) + 1)), zeros(Bool, Int(_init_arg_32464[]) * Int(_init_arg_32465[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_32464[])))
                _init_arg_32464 = glam_release!(_init_arg_32464, glam_args)
                _init_arg_32465 = glam_release!(_init_arg_32465, glam_args)
                __active_32423_in_dense_32466 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _condition_32416, _delta_32379, _start_32380, D, ) = kernel_5a9fb5f7a4fb4a6180dcb7eb987bfbea(__D_bucket_32381_prev_32422, __active_32423_alt_32463, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _condition_32416, _delta_32379, _start_32380, D, __active_32423_in_dense_32466)
                while _condition_32416[]
                    _condition_32416 = glam_release!(_condition_32416, glam_args)
                    _lo_32407 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_32408 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_32381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_32406 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_32415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_1f2b6067c7c4438480033335ef0966e0(_start_32380, _bucket_32404, _delta_32379, D, __D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _lo_32407, _hi_32408, _D_bucket_32381, _count_32406, _condition_32415, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1))
                    _count_32406 = glam_release!(_count_32406, glam_args)
                    while _condition_32415[]
                        _condition_32415 = glam_release!(_condition_32415, glam_args)
                        _D_bucket_prev_32382 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), ))
                        _D_reached_32409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), ))
                        _count_32406 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_32415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_32455 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _init_arg_32456 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _D_bucket_prev_32382, _D_bucket_32381 = _D_bucket_32381, _D_bucket_prev_32382
                        (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _init_arg_32455, _init_arg_32456, _lo_32407, _start_32380, D, ) = kernel_fb3217521b014baf8cda67f8fc741df7(_D_bucket_32381, _G_L_32387, D, _lo_32407, _hi_32408, _active_32421, __D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _bucket_32404, _delta_32379, _start_32380, _D_bucket_prev_32382, _D_reached_32409, _count_32406, _condition_32415, _init_arg_32455, _init_arg_32456, finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), finch_size(_G_L_32387, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), finch_size(_D_reached_32409, 0), finch_size(_D_reached_32409, 1))
                        _D_reached_32409 = glam_release!(_D_reached_32409, glam_args)
                        _count_32406 = glam_release!(_count_32406, glam_args)
                        __active_32421_alt_32454 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_32455[]) * Int(_init_arg_32456[]))), Int(_init_arg_32456[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_32455[]) + 1)), zeros(Bool, Int(_init_arg_32455[]) * Int(_init_arg_32456[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_32455[])))
                        _init_arg_32455 = glam_release!(_init_arg_32455, glam_args)
                        _init_arg_32456 = glam_release!(_init_arg_32456, glam_args)
                        __active_32421_in_dense_32457 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_d8c719ae579546688f709cad9d04026f(__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_in_dense_32457)
                        while _condition_32415[]
                            _condition_32415 = glam_release!(_condition_32415, glam_args)
                            _active_32421 = glam_release!(_active_32421, glam_args)
                            _active_32421 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                            _D_reached_32409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                            _count_32406 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_32415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_cec42daeecb54409840ee5999f64a9d7(_D_bucket_prev_32382, _D_bucket_32381, _G_L_32387, D, _lo_32407, _hi_32408, __D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _bucket_32404, _delta_32379, _start_32380, _active_32421, _D_reached_32409, _count_32406, _condition_32415, finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), finch_size(_G_L_32387, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_32421, 0), finch_size(_active_32421, 1), finch_size(_D_reached_32409, 0), finch_size(_D_reached_32409, 1))
                            _D_reached_32409 = glam_release!(_D_reached_32409, glam_args)
                            _count_32406 = glam_release!(_count_32406, glam_args)
                            while _condition_32415[]
                                _condition_32415 = glam_release!(_condition_32415, glam_args)
                                if __active_32421_in_dense_32457[]
                                    __active_32421_in_dense_32457 = glam_release!(__active_32421_in_dense_32457, glam_args)
                                    _active_32421 = glam_release!(_active_32421, glam_args)
                                    _active_32421 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                                    __active_32421_nnz_32460 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    __active_32421_use_dense_32458 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_32421_to_sparse_32459 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_to_sparse_32459, __active_32421_use_dense_32458, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_b27079617be249adb2c0902ae5e11c38(_D_bucket_prev_32382, _D_bucket_32381, __D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _active_32421, __active_32421_nnz_32460, __active_32421_use_dense_32458, __active_32421_to_sparse_32459, finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), finch_size(_active_32421, 0), finch_size(_active_32421, 1))
                                    __active_32421_nnz_32460 = glam_release!(__active_32421_nnz_32460, glam_args)
                                    if __active_32421_to_sparse_32459[]
                                        __active_32421_to_sparse_32459 = glam_release!(__active_32421_to_sparse_32459, glam_args)
                                        __active_32421_alt_32454 = glam_release!(__active_32421_alt_32454, glam_args)
                                        __active_32421_alt_32454 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_32421, 0), finch_size(_active_32421, 1), ))
                                        (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_use_dense_32458, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_7468004da16949ec884e0609e9f2d151(_active_32421, __D_bucket_32381_prev_32422, __active_32421_use_dense_32458, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_alt_32454, finch_size(_active_32421, 0), finch_size(_active_32421, 1))
                                    else
                                        __active_32421_to_sparse_32459 = glam_release!(__active_32421_to_sparse_32459, glam_args)
                                    end
                                else
                                    __active_32421_in_dense_32457 = glam_release!(__active_32421_in_dense_32457, glam_args)
                                    __active_32421_alt_32454 = glam_release!(__active_32421_alt_32454, glam_args)
                                    __active_32421_alt_32454 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                                    (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_a95ea6da54b74787bc32dc353991be92(_D_bucket_prev_32382, _D_bucket_32381, __D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_alt_32454, finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1))
                                    __active_32421_stored_32461 = glam_dimension_size(__active_32421_alt_32454, 1)
                                    __active_32421_use_dense_32458 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_use_dense_32458, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_7d169187fbf74749a84f2f8afa72cad6(__active_32421_stored_32461, __active_32421_alt_32454, __D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_use_dense_32458)
                                    __active_32421_stored_32461 = glam_release!(__active_32421_stored_32461, glam_args)
                                    if __active_32421_use_dense_32458[]
                                        _active_32421 = glam_release!(_active_32421, glam_args)
                                        _active_32421 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_32421_alt_32454, 0), finch_size(__active_32421_alt_32454, 1), ))
                                        (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_use_dense_32458, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_3303d0c6e84a4cdcb125842adbe7bdbf(__active_32421_alt_32454, __D_bucket_32381_prev_32422, __active_32421_use_dense_32458, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _active_32421, finch_size(__active_32421_alt_32454, 0), finch_size(__active_32421_alt_32454, 1))
                                    end
                                end
                                __active_32421_in_dense_32457 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32421_use_dense_32458, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_793d8fc89942498eb20a00cae947daa3(__active_32421_use_dense_32458, __D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_in_dense_32457)
                                if __active_32421_use_dense_32458[]
                                    __active_32421_use_dense_32458 = glam_release!(__active_32421_use_dense_32458, glam_args)
                                    _D_reached_32409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_32421, 0), finch_size(_G_L_32387, 1), ))
                                    (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_prev_32382, _D_reached_32409, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_ec5fe77c0fba421798cfaf994cf50d55(_active_32421, _D_bucket_32381, _D_bucket_prev_32382, _G_L_32387, __D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _D_reached_32409, finch_size(_active_32421, 0), finch_size(_active_32421, 1), finch_size(_G_L_32387, 1))
                                    _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                                else
                                    __active_32421_use_dense_32458 = glam_release!(__active_32421_use_dense_32458, glam_args)
                                    _D_reached_32409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_32421_alt_32454, 0), finch_size(_G_L_32387, 1), ))
                                    (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_prev_32382, _D_reached_32409, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_6eca3b8df0a34084a59ebcc00ae392a6(__active_32421_alt_32454, _D_bucket_32381, _D_bucket_prev_32382, _G_L_32387, __D_bucket_32381_prev_32422, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _D_reached_32409, finch_size(__active_32421_alt_32454, 0), finch_size(__active_32421_alt_32454, 1), finch_size(_G_L_32387, 1))
                                    _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                                end
                                _D_bucket_32381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                _count_32406 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_32415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_ff759e156c7349feba65dbdd3279e0c4(D, _D_reached_32409, _lo_32407, _hi_32408, _D_bucket_prev_32382, __D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _start_32380, _D_bucket_32381, _count_32406, _condition_32415, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_32409, 0), finch_size(_D_reached_32409, 1), finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1))
                                _D_reached_32409 = glam_release!(_D_reached_32409, glam_args)
                                _count_32406 = glam_release!(_count_32406, glam_args)
                            end
                            _condition_32415 = glam_release!(_condition_32415, glam_args)
                            break
                        end
                        _condition_32415 = glam_release!(_condition_32415, glam_args)
                        __active_32421_in_alt_32462 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_alt_32462, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_df6692542c2644a78d92a629770cf498(__active_32421_in_dense_32457, __D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_in_alt_32462)
                        __active_32421_in_dense_32457 = glam_release!(__active_32421_in_dense_32457, glam_args)
                        _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                        _D_bucket_prev_32382 = glam_release!(_D_bucket_prev_32382, glam_args)
                        if __active_32421_in_alt_32462[]
                            __active_32421_in_alt_32462 = glam_release!(__active_32421_in_alt_32462, glam_args)
                            _active_32421 = glam_release!(_active_32421, glam_args)
                            _active_32421 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_32421_alt_32454, 0), finch_size(__active_32421_alt_32454, 1), ))
                            (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_66715c3bbd3547719d535887c0aa9a88(__active_32421_alt_32454, __D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _active_32421, finch_size(__active_32421_alt_32454, 0), finch_size(__active_32421_alt_32454, 1))
                            __active_32421_alt_32454 = glam_release!(__active_32421_alt_32454, glam_args)
                        else
                            __active_32421_in_alt_32462 = glam_release!(__active_32421_in_alt_32462, glam_args)
                            __active_32421_alt_32454 = glam_release!(__active_32421_alt_32454, glam_args)
                        end
                        break
                    end
                    _condition_32415 = glam_release!(_condition_32415, glam_args)
                    _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                    _D_bucket_32381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_32423 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_heavy_32412 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _remaining_32405 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_32416 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _condition_32416, _delta_32379, _start_32380, D, ) = kernel_c638fd0b736f46c8a79736ddd5439cc8(D, _lo_32407, _hi_32408, __D_bucket_32381_prev_32422, _G_H_32390, _bucket_32404, _start_32380, _delta_32379, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_L_32387, _active_32421, _D_bucket_32381, _active_32423, _D_reached_heavy_32412, _remaining_32405, _condition_32416, finch_size(D, 0), finch_size(D, 1), finch_size(__D_bucket_32381_prev_32422, 0), finch_size(__D_bucket_32381_prev_32422, 1), finch_size(_G_H_32390, 1), finch_size(_active_32423, 0), finch_size(_active_32423, 1), finch_size(_D_reached_heavy_32412, 0), finch_size(_D_reached_heavy_32412, 1))
                    _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                    _D_reached_heavy_32412 = glam_release!(_D_reached_heavy_32412, glam_args)
                    _hi_32408 = glam_release!(_hi_32408, glam_args)
                    _lo_32407 = glam_release!(_lo_32407, glam_args)
                    _remaining_32405 = glam_release!(_remaining_32405, glam_args)
                    while _condition_32416[]
                        _condition_32416 = glam_release!(_condition_32416, glam_args)
                        _lo_32407 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_32408 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_32381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _count_32406 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_32415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_dc2d8aa5c5af422087e01f26b7f2610a(_start_32380, _bucket_32404, _delta_32379, D, __D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _lo_32407, _hi_32408, _D_bucket_32381, _count_32406, _condition_32415, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1))
                        _count_32406 = glam_release!(_count_32406, glam_args)
                        while _condition_32415[]
                            _condition_32415 = glam_release!(_condition_32415, glam_args)
                            _D_bucket_prev_32382 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), ))
                            _D_reached_32409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), ))
                            _count_32406 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_32415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_32455 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _init_arg_32456 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _D_bucket_prev_32382, _D_bucket_32381 = _D_bucket_32381, _D_bucket_prev_32382
                            (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _init_arg_32455, _init_arg_32456, _lo_32407, _start_32380, D, ) = kernel_47f3ce5d98174a0d9a85865af5fc1b9e(_D_bucket_32381, _G_L_32387, D, _lo_32407, _hi_32408, _active_32421, __D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _active_32423, _bucket_32404, _delta_32379, _start_32380, _D_bucket_prev_32382, _D_reached_32409, _count_32406, _condition_32415, _init_arg_32455, _init_arg_32456, finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), finch_size(_G_L_32387, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), finch_size(_D_reached_32409, 0), finch_size(_D_reached_32409, 1))
                            _D_reached_32409 = glam_release!(_D_reached_32409, glam_args)
                            _count_32406 = glam_release!(_count_32406, glam_args)
                            __active_32421_alt_32454 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_32455[]) * Int(_init_arg_32456[]))), Int(_init_arg_32456[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_32455[]) + 1)), zeros(Bool, Int(_init_arg_32455[]) * Int(_init_arg_32456[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_32455[])))
                            _init_arg_32455 = glam_release!(_init_arg_32455, glam_args)
                            _init_arg_32456 = glam_release!(_init_arg_32456, glam_args)
                            __active_32421_in_dense_32457 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_aa4cdbcb59564782a98a4dab1b6dbd9f(__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_in_dense_32457)
                            while _condition_32415[]
                                _condition_32415 = glam_release!(_condition_32415, glam_args)
                                _active_32421 = glam_release!(_active_32421, glam_args)
                                _active_32421 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                                _D_reached_32409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                                _count_32406 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_32415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_4a2fc258639f4c6aa50560a076518119(_D_bucket_prev_32382, _D_bucket_32381, _G_L_32387, D, _lo_32407, _hi_32408, __D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _active_32423, _bucket_32404, _delta_32379, _start_32380, _active_32421, _D_reached_32409, _count_32406, _condition_32415, finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1), finch_size(_G_L_32387, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_32421, 0), finch_size(_active_32421, 1), finch_size(_D_reached_32409, 0), finch_size(_D_reached_32409, 1))
                                _D_reached_32409 = glam_release!(_D_reached_32409, glam_args)
                                _count_32406 = glam_release!(_count_32406, glam_args)
                                while _condition_32415[]
                                    _condition_32415 = glam_release!(_condition_32415, glam_args)
                                    if __active_32421_in_dense_32457[]
                                        __active_32421_in_dense_32457 = glam_release!(__active_32421_in_dense_32457, glam_args)
                                        _active_32421 = glam_release!(_active_32421, glam_args)
                                        _active_32421 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                                        __active_32421_nnz_32460 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                        __active_32421_use_dense_32458 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_32421_to_sparse_32459 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_to_sparse_32459, __active_32421_use_dense_32458, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_d5f1c3ece2514331a86828d37531d62b(_D_bucket_prev_32382, _D_bucket_32381, __D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _active_32421, __active_32421_nnz_32460, __active_32421_use_dense_32458, __active_32421_to_sparse_32459, finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), finch_size(_active_32421, 0), finch_size(_active_32421, 1))
                                        __active_32421_nnz_32460 = glam_release!(__active_32421_nnz_32460, glam_args)
                                        if __active_32421_to_sparse_32459[]
                                            __active_32421_to_sparse_32459 = glam_release!(__active_32421_to_sparse_32459, glam_args)
                                            __active_32421_alt_32454 = glam_release!(__active_32421_alt_32454, glam_args)
                                            __active_32421_alt_32454 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_32421, 0), finch_size(_active_32421, 1), ))
                                            (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_use_dense_32458, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_dd7b93c78103488e9a391cfa215615bf(_active_32421, __D_bucket_32381_prev_32422, __active_32421_use_dense_32458, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_alt_32454, finch_size(_active_32421, 0), finch_size(_active_32421, 1))
                                        else
                                            __active_32421_to_sparse_32459 = glam_release!(__active_32421_to_sparse_32459, glam_args)
                                        end
                                    else
                                        __active_32421_in_dense_32457 = glam_release!(__active_32421_in_dense_32457, glam_args)
                                        __active_32421_alt_32454 = glam_release!(__active_32421_alt_32454, glam_args)
                                        __active_32421_alt_32454 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1), ))
                                        (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_18d8d16054174d4d857c979f618f8a4e(_D_bucket_prev_32382, _D_bucket_32381, __D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_alt_32454, finch_size(_D_bucket_prev_32382, 0), finch_size(_D_bucket_prev_32382, 1))
                                        __active_32421_stored_32461 = glam_dimension_size(__active_32421_alt_32454, 1)
                                        __active_32421_use_dense_32458 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_use_dense_32458, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_418d6bd7a9a7439fa7480b8aa416c555(__active_32421_stored_32461, __active_32421_alt_32454, __D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_use_dense_32458)
                                        __active_32421_stored_32461 = glam_release!(__active_32421_stored_32461, glam_args)
                                        if __active_32421_use_dense_32458[]
                                            _active_32421 = glam_release!(_active_32421, glam_args)
                                            _active_32421 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_32421_alt_32454, 0), finch_size(__active_32421_alt_32454, 1), ))
                                            (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_use_dense_32458, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_72bd01163e6241b690d0a1e3bbd567ea(__active_32421_alt_32454, __D_bucket_32381_prev_32422, __active_32421_use_dense_32458, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _active_32421, finch_size(__active_32421_alt_32454, 0), finch_size(__active_32421_alt_32454, 1))
                                        end
                                    end
                                    __active_32421_in_dense_32457 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32421_use_dense_32458, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_143ecea27c8b478faf31a9d27f48e138(__active_32421_use_dense_32458, __D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_in_dense_32457)
                                    if __active_32421_use_dense_32458[]
                                        __active_32421_use_dense_32458 = glam_release!(__active_32421_use_dense_32458, glam_args)
                                        _D_reached_32409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_32421, 0), finch_size(_G_L_32387, 1), ))
                                        (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_prev_32382, _D_reached_32409, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_c2ee3b6f13fc4f57ba4a7777c25c5981(_active_32421, _D_bucket_32381, _D_bucket_prev_32382, _G_L_32387, __D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _D_reached_32409, finch_size(_active_32421, 0), finch_size(_active_32421, 1), finch_size(_G_L_32387, 1))
                                        _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                                    else
                                        __active_32421_use_dense_32458 = glam_release!(__active_32421_use_dense_32458, glam_args)
                                        _D_reached_32409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_32421_alt_32454, 0), finch_size(_G_L_32387, 1), ))
                                        (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_prev_32382, _D_reached_32409, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_269aa48245b04f40a7f6b5ef11e76da5(__active_32421_alt_32454, _D_bucket_32381, _D_bucket_prev_32382, _G_L_32387, __D_bucket_32381_prev_32422, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _D_reached_32409, finch_size(__active_32421_alt_32454, 0), finch_size(__active_32421_alt_32454, 1), finch_size(_G_L_32387, 1))
                                        _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                                    end
                                    _D_bucket_32381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                    _count_32406 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    _condition_32415 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _D_bucket_prev_32382, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _condition_32415, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_edbd84a01dd14c2a91f7eaa97a626516(D, _D_reached_32409, _lo_32407, _hi_32408, _D_bucket_prev_32382, __D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_dense_32457, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, _D_bucket_32381, _count_32406, _condition_32415, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_32409, 0), finch_size(_D_reached_32409, 1), finch_size(_D_bucket_32381, 0), finch_size(_D_bucket_32381, 1))
                                    _D_reached_32409 = glam_release!(_D_reached_32409, glam_args)
                                    _count_32406 = glam_release!(_count_32406, glam_args)
                                end
                                _condition_32415 = glam_release!(_condition_32415, glam_args)
                                break
                            end
                            _condition_32415 = glam_release!(_condition_32415, glam_args)
                            __active_32421_in_alt_32462 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32421_in_alt_32462, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_72a702fe085f4330abddfd7cf7ee0cb1(__active_32421_in_dense_32457, __D_bucket_32381_prev_32422, __active_32421_alt_32454, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, __active_32421_in_alt_32462)
                            __active_32421_in_dense_32457 = glam_release!(__active_32421_in_dense_32457, glam_args)
                            _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                            _D_bucket_prev_32382 = glam_release!(_D_bucket_prev_32382, glam_args)
                            if __active_32421_in_alt_32462[]
                                __active_32421_in_alt_32462 = glam_release!(__active_32421_in_alt_32462, glam_args)
                                _active_32421 = glam_release!(_active_32421, glam_args)
                                _active_32421 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_32421_alt_32454, 0), finch_size(__active_32421_alt_32454, 1), ))
                                (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, ) = kernel_dfcfe6be66a14cf38dd8071c92e13dc5(__active_32421_alt_32454, __D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32423, _bucket_32404, _delta_32379, _hi_32408, _lo_32407, _start_32380, D, _active_32421, finch_size(__active_32421_alt_32454, 0), finch_size(__active_32421_alt_32454, 1))
                                __active_32421_alt_32454 = glam_release!(__active_32421_alt_32454, glam_args)
                            else
                                __active_32421_in_alt_32462 = glam_release!(__active_32421_in_alt_32462, glam_args)
                                __active_32421_alt_32454 = glam_release!(__active_32421_alt_32454, glam_args)
                            end
                            break
                        end
                        _condition_32415 = glam_release!(_condition_32415, glam_args)
                        _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                        _D_bucket_32381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, D, ) = kernel_778c6231e55f48dbb446de257dd3b0e2(D, _lo_32407, _hi_32408, __D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, _D_bucket_32381, finch_size(D, 0), finch_size(D, 1))
                        _hi_32408 = glam_release!(_hi_32408, glam_args)
                        _lo_32407 = glam_release!(_lo_32407, glam_args)
                        if __active_32423_in_dense_32466[]
                            __active_32423_in_dense_32466 = glam_release!(__active_32423_in_dense_32466, glam_args)
                            _active_32423 = glam_release!(_active_32423, glam_args)
                            _active_32423 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_32381_prev_32422, 0), finch_size(__D_bucket_32381_prev_32422, 1), ))
                            __active_32423_nnz_32469 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __active_32423_use_dense_32467 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_32423_to_sparse_32468 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_to_sparse_32468, __active_32423_use_dense_32467, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, D, ) = kernel_e81d3dcb267145c6a912f38f1764c4e8(__D_bucket_32381_prev_32422, _D_bucket_32381, __active_32423_alt_32463, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _start_32380, D, _active_32423, __active_32423_nnz_32469, __active_32423_use_dense_32467, __active_32423_to_sparse_32468, finch_size(__D_bucket_32381_prev_32422, 0), finch_size(__D_bucket_32381_prev_32422, 1), finch_size(_active_32423, 0), finch_size(_active_32423, 1))
                            __active_32423_nnz_32469 = glam_release!(__active_32423_nnz_32469, glam_args)
                            if __active_32423_to_sparse_32468[]
                                __active_32423_to_sparse_32468 = glam_release!(__active_32423_to_sparse_32468, glam_args)
                                __active_32423_alt_32463 = glam_release!(__active_32423_alt_32463, glam_args)
                                __active_32423_alt_32463 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_32423, 0), finch_size(_active_32423, 1), ))
                                (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_use_dense_32467, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, D, ) = kernel_21f6f5ab7b58475db5f9c40810956733(_active_32423, __D_bucket_32381_prev_32422, __active_32423_use_dense_32467, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _start_32380, D, __active_32423_alt_32463, finch_size(_active_32423, 0), finch_size(_active_32423, 1))
                            else
                                __active_32423_to_sparse_32468 = glam_release!(__active_32423_to_sparse_32468, glam_args)
                            end
                        else
                            __active_32423_in_dense_32466 = glam_release!(__active_32423_in_dense_32466, glam_args)
                            __active_32423_alt_32463 = glam_release!(__active_32423_alt_32463, glam_args)
                            __active_32423_alt_32463 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_32381_prev_32422, 0), finch_size(__D_bucket_32381_prev_32422, 1), ))
                            (__D_bucket_32381_prev_32422, __active_32423_alt_32463, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, D, ) = kernel_ff64dadefe714384ac7beb397a3e8fe9(__D_bucket_32381_prev_32422, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, D, __active_32423_alt_32463, finch_size(__D_bucket_32381_prev_32422, 0), finch_size(__D_bucket_32381_prev_32422, 1))
                            __active_32423_stored_32470 = glam_dimension_size(__active_32423_alt_32463, 1)
                            __active_32423_use_dense_32467 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_use_dense_32467, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, D, ) = kernel_34d8d9a8c4fd4a868100ed304a1192a4(__active_32423_stored_32470, __active_32423_alt_32463, __D_bucket_32381_prev_32422, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, D, __active_32423_use_dense_32467)
                            __active_32423_stored_32470 = glam_release!(__active_32423_stored_32470, glam_args)
                            if __active_32423_use_dense_32467[]
                                _active_32423 = glam_release!(_active_32423, glam_args)
                                _active_32423 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_32423_alt_32463, 0), finch_size(__active_32423_alt_32463, 1), ))
                                (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_use_dense_32467, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, D, ) = kernel_ab8106dc69974a2fb58a3c1bf7e26f81(__active_32423_alt_32463, __D_bucket_32381_prev_32422, __active_32423_use_dense_32467, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _start_32380, D, _active_32423, finch_size(__active_32423_alt_32463, 0), finch_size(__active_32423_alt_32463, 1))
                            end
                        end
                        __active_32423_in_dense_32466 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, __active_32423_use_dense_32467, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, D, ) = kernel_9cf858910dcd40599a1078dfa699d11e(__active_32423_use_dense_32467, __D_bucket_32381_prev_32422, __active_32423_alt_32463, _D_bucket_32381, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, D, __active_32423_in_dense_32466)
                        if __active_32423_use_dense_32467[]
                            __active_32423_use_dense_32467 = glam_release!(__active_32423_use_dense_32467, glam_args)
                            _D_reached_heavy_32412 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_32423, 0), finch_size(_G_H_32390, 1), ))
                            (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_reached_heavy_32412, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, D, ) = kernel_d150429d548845069ade7baf43988f5d(_active_32423, _D_bucket_32381, __D_bucket_32381_prev_32422, _G_H_32390, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_L_32387, _active_32421, _bucket_32404, _delta_32379, _start_32380, D, _D_reached_heavy_32412, finch_size(_active_32423, 0), finch_size(_active_32423, 1), finch_size(_G_H_32390, 1))
                            _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                        else
                            __active_32423_use_dense_32467 = glam_release!(__active_32423_use_dense_32467, glam_args)
                            _D_reached_heavy_32412 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_32423_alt_32463, 0), finch_size(_G_H_32390, 1), ))
                            (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _D_reached_heavy_32412, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, D, ) = kernel_7f73ab85b55e46a9a270fe0a950eaeed(__active_32423_alt_32463, _D_bucket_32381, __D_bucket_32381_prev_32422, _G_H_32390, __active_32423_in_dense_32466, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _delta_32379, _start_32380, D, _D_reached_heavy_32412, finch_size(__active_32423_alt_32463, 0), finch_size(__active_32423_alt_32463, 1), finch_size(_G_H_32390, 1))
                            _D_bucket_32381 = glam_release!(_D_bucket_32381, glam_args)
                        end
                        _remaining_32405 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_32416 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _bucket_32404, _condition_32416, _delta_32379, _start_32380, D, ) = kernel_0bc324a0ddaa41b2ba117559603210f2(D, _D_reached_heavy_32412, _bucket_32404, _start_32380, _delta_32379, __D_bucket_32381_prev_32422, __active_32423_alt_32463, __active_32423_in_dense_32466, _G_H_32390, _G_L_32387, _active_32421, _active_32423, _remaining_32405, _condition_32416, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_32412, 0), finch_size(_D_reached_heavy_32412, 1))
                        _D_reached_heavy_32412 = glam_release!(_D_reached_heavy_32412, glam_args)
                        _remaining_32405 = glam_release!(_remaining_32405, glam_args)
                    end
                    _condition_32416 = glam_release!(_condition_32416, glam_args)
                    break
                end
                _condition_32416 = glam_release!(_condition_32416, glam_args)
                __active_32423_in_alt_32471 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_32423_in_alt_32471, D, ) = kernel_51ebdf984f7d433d8683630f2425588a(__active_32423_in_dense_32466, D, __active_32423_in_alt_32471)
                __D_bucket_32381_prev_32422 = glam_release!(__D_bucket_32381_prev_32422, glam_args)
                __active_32423_alt_32463 = glam_release!(__active_32423_alt_32463, glam_args)
                __active_32423_in_dense_32466 = glam_release!(__active_32423_in_dense_32466, glam_args)
                _G_H_32390 = glam_release!(_G_H_32390, glam_args)
                _G_L_32387 = glam_release!(_G_L_32387, glam_args)
                _active_32421 = glam_release!(_active_32421, glam_args)
                _active_32423 = glam_release!(_active_32423, glam_args)
                _bucket_32404 = glam_release!(_bucket_32404, glam_args)
                _delta_32379 = glam_release!(_delta_32379, glam_args)
                _start_32380 = glam_release!(_start_32380, glam_args)
                if __active_32423_in_alt_32471[]
                    __active_32423_in_alt_32471 = glam_release!(__active_32423_in_alt_32471, glam_args)
                else
                    __active_32423_in_alt_32471 = glam_release!(__active_32423_in_alt_32471, glam_args)
                end
                break
            end
            _condition_32416 = glam_release!(_condition_32416, glam_args)
            _G_H_32390 = glam_release!(_G_H_32390, glam_args)
            _G_L_32387 = glam_release!(_G_L_32387, glam_args)
            _bucket_32404 = glam_release!(_bucket_32404, glam_args)
            _delta_32379 = glam_release!(_delta_32379, glam_args)
            _start_32380 = glam_release!(_start_32380, glam_args)
        end
    else
        _condition_32419 = glam_release!(_condition_32419, glam_args)
        _changed_32537 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_32537, D, G, ) = kernel_2e0f94b318964c5db05a2722439d82a6(D, G, _changed_32537)
        while _changed_32537[]
            _changed_32537 = glam_release!(_changed_32537, glam_args)
            _D_prev_32424 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_32434 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_32435 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_D_prev_32424, _init_arg_32434, _init_arg_32435, D, G, ) = kernel_a037e3e1c89142cab7da1717b64288a4(D, G, _D_prev_32424, _init_arg_32434, _init_arg_32435, finch_size(D, 0), finch_size(D, 1))
            _active_32425 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_32434[]) * Int(_init_arg_32435[]))), Int(_init_arg_32435[])), Int(_init_arg_32434[])))
            _init_arg_32434 = glam_release!(_init_arg_32434, glam_args)
            _init_arg_32435 = glam_release!(_init_arg_32435, glam_args)
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_32473 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_32474 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_D_prev_32424, _init_arg_32473, _init_arg_32474, D, G, ) = kernel_8ef59bd34f904dccb55527892bc69795(D, G, _active_32425, _D_prev_32424, D_new, _init_arg_32473, _init_arg_32474, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _active_32425 = glam_release!(_active_32425, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_32425_alt_32472 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_32473[]) * Int(_init_arg_32474[]))), Int(_init_arg_32474[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_32473[]) + 1)), zeros(Bool, Int(_init_arg_32473[]) * Int(_init_arg_32474[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_32473[])))
            _init_arg_32473 = glam_release!(_init_arg_32473, glam_args)
            _init_arg_32474 = glam_release!(_init_arg_32474, glam_args)
            __active_32425_in_dense_32475 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_32528 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _changed_32528, D, G, ) = kernel_db2ef5105bb44823a93caa1f1360c837(__active_32425_alt_32472, _D_prev_32424, D, G, __active_32425_in_dense_32475, _changed_32528)
            while _changed_32528[]
                _changed_32528 = glam_release!(_changed_32528, glam_args)
                _active_32425 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_32424, 0), finch_size(_D_prev_32424, 1), ))
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_32424, 0), finch_size(_D_prev_32424, 1), ))
                (__active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _active_32425, D, G, ) = kernel_0232f7c0aa6f4b00ab5e1d374ca2fd40(_D_prev_32424, D, G, __active_32425_alt_32472, __active_32425_in_dense_32475, _active_32425, D_new, finch_size(_D_prev_32424, 0), finch_size(_D_prev_32424, 1), finch_size(G, 1), finch_size(_active_32425, 0), finch_size(_active_32425, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                D_new = glam_release!(D_new, glam_args)
                _G_T_32506 = glam_transpose(G, (1, 0,))
                _G_stored_32508 = glam_dimension_size(G, 1)
                __G_T_32506_stored_32507 = glam_dimension_size(_G_T_32506, 1)
                __G_T_32512_stored_32514 = glam_dimension_size(_G_T_32506, 1)
                _changed_32519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, _changed_32519, D, G, ) = kernel_706f117c72ec4cad8f680a758ff8e824(__G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, G, _changed_32519)
                while _changed_32519[]
                    _changed_32519 = glam_release!(_changed_32519, glam_args)
                    __D_prev_32424_prev_32520 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_32424, 0), finch_size(_D_prev_32424, 1), ))
                    (__D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, G, ) = kernel_d3ba01187b5d4c0d97d114af87b20cfc(_D_prev_32424, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _G_T_32506, _G_stored_32508, _active_32425, D, G, __D_prev_32424_prev_32520, finch_size(_D_prev_32424, 0), finch_size(_D_prev_32424, 1))
                    if __active_32425_in_dense_32475[]
                        __active_32425_in_dense_32475 = glam_release!(__active_32425_in_dense_32475, glam_args)
                        _active_32425 = glam_release!(_active_32425, glam_args)
                        _active_32425 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_32424, 0), finch_size(_D_prev_32424, 1), ))
                        __active_32425_nnz_32478 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __active_32425_use_dense_32476 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_32425_to_sparse_32477 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_to_sparse_32477, __active_32425_use_dense_32476, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, G, ) = kernel_2a47d6b3a73f42e8b2424d16a8944a98(_D_prev_32424, D, __D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, _G_T_32506, _G_stored_32508, G, _active_32425, __active_32425_nnz_32478, __active_32425_use_dense_32476, __active_32425_to_sparse_32477, finch_size(_D_prev_32424, 0), finch_size(_D_prev_32424, 1), finch_size(_active_32425, 0), finch_size(_active_32425, 1))
                        __active_32425_nnz_32478 = glam_release!(__active_32425_nnz_32478, glam_args)
                        if __active_32425_to_sparse_32477[]
                            __active_32425_to_sparse_32477 = glam_release!(__active_32425_to_sparse_32477, glam_args)
                            __active_32425_alt_32472 = glam_release!(__active_32425_alt_32472, glam_args)
                            __active_32425_alt_32472 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_32425, 0), finch_size(_active_32425, 1), ))
                            (__D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_use_dense_32476, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, G, ) = kernel_1ad202697a1d4c00a94da0872ef4a6cf(_active_32425, __D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_use_dense_32476, _D_prev_32424, _G_T_32506, _G_stored_32508, D, G, __active_32425_alt_32472, finch_size(_active_32425, 0), finch_size(_active_32425, 1))
                        else
                            __active_32425_to_sparse_32477 = glam_release!(__active_32425_to_sparse_32477, glam_args)
                        end
                    else
                        __active_32425_in_dense_32475 = glam_release!(__active_32425_in_dense_32475, glam_args)
                        __active_32425_alt_32472 = glam_release!(__active_32425_alt_32472, glam_args)
                        __active_32425_alt_32472 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_32424, 0), finch_size(_D_prev_32424, 1), ))
                        (__D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, G, ) = kernel_6c287b7bda9942148ae118beea0a423f(_D_prev_32424, D, __D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, _G_T_32506, _G_stored_32508, _active_32425, G, __active_32425_alt_32472, finch_size(_D_prev_32424, 0), finch_size(_D_prev_32424, 1))
                        __active_32425_stored_32479 = glam_dimension_size(__active_32425_alt_32472, 1)
                        __active_32425_use_dense_32476 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_use_dense_32476, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, G, ) = kernel_0dfc0b0512284b2ab6dc4902e866e6a6(__active_32425_stored_32479, __active_32425_alt_32472, __D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, G, __active_32425_use_dense_32476)
                        __active_32425_stored_32479 = glam_release!(__active_32425_stored_32479, glam_args)
                        if __active_32425_use_dense_32476[]
                            _active_32425 = glam_release!(_active_32425, glam_args)
                            _active_32425 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_32425_alt_32472, 0), finch_size(__active_32425_alt_32472, 1), ))
                            (__D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_use_dense_32476, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, G, ) = kernel_9d907a05eeab4f35957fd1703c0df2b2(__active_32425_alt_32472, __D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_use_dense_32476, _D_prev_32424, _G_T_32506, _G_stored_32508, D, G, _active_32425, finch_size(__active_32425_alt_32472, 0), finch_size(__active_32425_alt_32472, 1))
                        end
                    end
                    __active_32425_in_dense_32475 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, __active_32425_use_dense_32476, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, G, ) = kernel_7d723874659045638663a4e7b4bd0027(__active_32425_use_dense_32476, __D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, G, __active_32425_in_dense_32475)
                    if __active_32425_use_dense_32476[]
                        __active_32425_use_dense_32476 = glam_release!(__active_32425_use_dense_32476, glam_args)
                        _push_pull_cost_32509 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_32510 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_32511 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, _push_pull_condition_32511, D, G, ) = kernel_e1d8c39fb1684d3b8db3372554e6e412(_active_32425, D, _D_prev_32424, _G_T_32506, __G_T_32506_stored_32507, G, _G_stored_32508, __D_prev_32424_prev_32520, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _push_pull_cost_32509, _push_pull_cost_32510, _push_pull_condition_32511, finch_size(_active_32425, 0), finch_size(_active_32425, 1))
                        _push_pull_cost_32509 = glam_release!(_push_pull_cost_32509, glam_args)
                        _push_pull_cost_32510 = glam_release!(_push_pull_cost_32510, glam_args)
                        if _push_pull_condition_32511[]
                            _push_pull_condition_32511 = glam_release!(_push_pull_condition_32511, glam_args)
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_32425, 0), finch_size(_G_T_32506, 0), ))
                            _short_circuit_37681 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, D_new, G, ) = kernel_28d72cf02e02460d813fbcfcaa6635aa(_active_32425, _G_T_32506, __D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _G_stored_32508, D, G, D_new, _short_circuit_37681, finch_size(_active_32425, 0), finch_size(_active_32425, 1), finch_size(_G_T_32506, 0))
                            _short_circuit_37681 = glam_release!(_short_circuit_37681, glam_args)
                        else
                            _push_pull_condition_32511 = glam_release!(_push_pull_condition_32511, glam_args)
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_32425, 0), finch_size(G, 1), ))
                            (__D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, D_new, G, ) = kernel_5c4973a9fee944ff80476dbbeb6a6702(_active_32425, G, __D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _G_T_32506, _G_stored_32508, D, D_new, finch_size(_active_32425, 0), finch_size(_active_32425, 1), finch_size(G, 1))
                        end
                    else
                        __active_32425_use_dense_32476 = glam_release!(__active_32425_use_dense_32476, glam_args)
                        (__D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, G, ) = kernel_39ad92bf40ca46a3bafc1e618961bcfc(__active_32425_alt_32472, D, _D_prev_32424, __D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_in_dense_32475, _G_T_32506, _G_stored_32508, _active_32425, G, finch_size(__active_32425_alt_32472, 0), finch_size(__active_32425_alt_32472, 1))
                        ___active_32425_alt_32472_stored_32513 = glam_dimension_size(__active_32425_alt_32472, 1)
                        _push_pull_cost_32516 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_32517 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_32518 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, _push_pull_condition_32518, D, G, ) = kernel_9c8b73469bb54a5985955ebfaf0c9e93(__active_32425_alt_32472, _G_T_32506, ___active_32425_alt_32472_stored_32513, __G_T_32512_stored_32514, G, _G_stored_32508, __D_prev_32424_prev_32520, __G_T_32506_stored_32507, __active_32425_in_dense_32475, _D_prev_32424, _active_32425, D, _push_pull_cost_32516, _push_pull_cost_32517, _push_pull_condition_32518)
                        ___active_32425_alt_32472_stored_32513 = glam_release!(___active_32425_alt_32472_stored_32513, glam_args)
                        _push_pull_cost_32516 = glam_release!(_push_pull_cost_32516, glam_args)
                        _push_pull_cost_32517 = glam_release!(_push_pull_cost_32517, glam_args)
                        if _push_pull_condition_32518[]
                            _push_pull_condition_32518 = glam_release!(_push_pull_condition_32518, glam_args)
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_32425_alt_32472, 0), finch_size(_G_T_32506, 0), ))
                            _short_circuit_37814 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, D_new, G, ) = kernel_e73c697abd0a446dac143b6884cb5df4(__active_32425_alt_32472, _G_T_32506, __D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_in_dense_32475, _D_prev_32424, _G_stored_32508, _active_32425, D, G, D_new, _short_circuit_37814, finch_size(__active_32425_alt_32472, 0), finch_size(__active_32425_alt_32472, 1), finch_size(_G_T_32506, 0))
                            _short_circuit_37814 = glam_release!(_short_circuit_37814, glam_args)
                        else
                            _push_pull_condition_32518 = glam_release!(_push_pull_condition_32518, glam_args)
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_32425_alt_32472, 0), finch_size(G, 1), ))
                            (__D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, D_new, G, ) = kernel_df16164cc16a4b8e875732c271dc44be(__active_32425_alt_32472, G, __D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_in_dense_32475, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, D, D_new, finch_size(__active_32425_alt_32472, 0), finch_size(__active_32425_alt_32472, 1), finch_size(G, 1))
                        end
                    end
                    __D_prev_32424_changed_32523 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_32527 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_32519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _D_prev_32424, _G_T_32506, _G_stored_32508, _active_32425, _changed_32519, D, G, ) = kernel_33e54bbc361942229b76270ab49ad184(D, D_new, _D_prev_32424, __D_prev_32424_prev_32520, __G_T_32506_stored_32507, __G_T_32512_stored_32514, __active_32425_alt_32472, __active_32425_in_dense_32475, _G_T_32506, _G_stored_32508, _active_32425, G, __D_prev_32424_changed_32523, _D_changed_32527, _changed_32519, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_32424, 0), finch_size(_D_prev_32424, 1))
                    __D_prev_32424_changed_32523 = glam_release!(__D_prev_32424_changed_32523, glam_args)
                    __D_prev_32424_prev_32520 = glam_release!(__D_prev_32424_prev_32520, glam_args)
                    _D_changed_32527 = glam_release!(_D_changed_32527, glam_args)
                    D_new = glam_release!(D_new, glam_args)
                end
                _changed_32519 = glam_release!(_changed_32519, glam_args)
                break
            end
            _changed_32528 = glam_release!(_changed_32528, glam_args)
            __active_32425_in_alt_32480 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_32425_in_alt_32480, D, ) = kernel_51ebdf984f7d433d8683630f2425588a(__active_32425_in_dense_32475, D, __active_32425_in_alt_32480)
            __active_32425_alt_32472 = glam_release!(__active_32425_alt_32472, glam_args)
            __active_32425_in_dense_32475 = glam_release!(__active_32425_in_dense_32475, glam_args)
            _D_prev_32424 = glam_release!(_D_prev_32424, glam_args)
            _active_32425 = glam_release!(_active_32425, glam_args)
            if __active_32425_in_alt_32480[]
                __active_32425_in_alt_32480 = glam_release!(__active_32425_in_alt_32480, glam_args)
            else
                __active_32425_in_alt_32480 = glam_release!(__active_32425_in_alt_32480, glam_args)
            end
            break
        end
        _changed_32537 = glam_release!(_changed_32537, glam_args)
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
