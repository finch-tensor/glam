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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16391 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#16434_nnz#16477, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #init_arg#16391, G, source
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), #ok#16427 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16428 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16434_nnz#16477, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #condition#16428, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_68a99c47c1e043afb623e542b17fa8ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v11)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v7 .= true
        for v12 = 1:v10
            for v13 = 1:v11
                v7[] &= (0 <= v2[v13,v12])
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= v7[]
        return v3,v4,v5,v6,v8,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#16397 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#16393, #init_arg#16397, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
    Finch.@finch_kernel function kernel_f5febd6deb4d4845962cc7587116a1b2(v0,v1,v2,v3,v4,v5)
        v2 .= 0.0
        v2[] <<Finch.initwrite(0.0)>>= 2.0
        v3 .= Inf
        for v8 = 1:v5
            v3[] <<min>>= v0[v8]
        end
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v4,v3,v0,v1
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#16405 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16426 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16395, #condition#16426, #delta#16393, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_84d370e70f4a4393934234a791bafae2(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= true
        for v11 = 1:v7
            for v12 = 1:v8
                v5[] &= Finch.or(isequal(v0[v12,v11],Inf),!((v1[] <= v0[v12,v11])))
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v5[]
        return v2,v6,v1,v3,v4,v0
    end
end)

# block kernel 4
# arguments: #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16407 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16414 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16435 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#16406, #condition#16414, #delta#16393, #init_arg#16435, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_ea6ffbccfcb44128bc3aaad69e1a2257(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 0
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v5,v7,v1,v8,v2,v3,v4
    end
end)

# block kernel 5
# arguments: #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16408 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16395, #active#16429, #bucket#16406, #condition#16413, #delta#16393, #hi#16410, #lo#16409, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_10dbe2b6142a45fca02ceaa373371442(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v16 = 1:v11
            v8[v16] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v16] >= v6[]),(v3[v16] < v7[])),v3[v16],Inf)
        end
        v9 .= 0
        for v17 = 1:v15
            v9[] += !isequal(v8[v17],Inf)
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v8,v4,v1,v10,v2,v7,v6,v0,v3,v5
    end
end)

# block kernel 6
# arguments: #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16411 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16408 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16413 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16441 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#16395, #D_bucket_prev#16396, #active#16429, #bucket#16406, #condition#16413, #delta#16393, #hi#16410, #init_arg#16441, #lo#16409, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = 1
        v16 = 1
        v17 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_793b684941bf44799825c851be29efd2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v17,v19,v20)
        v10 .= Inf
        for v21 = 1:v19
            if !isequal(v9[v21],Inf)
                for v22 = 1:v16
                    if !isequal((v9[v21] + v1[v22,v21]),Inf)
                        v10[v22] <<min>>= (v9[v21] + v1[v22,v21])
                    end
                end
            end
        end
        for v23 = 1:v20
            v2[v23] <<min>>= v10[v23]
        end
        v0 .= Inf
        for v24 = 1:v17
            v0[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v24] >= v3[]),(v2[v24] < v4[])),v2[v24],Inf)
        end
        v11 .= 0
        for v25 = 1:v14
            v11[] += !isequal(v0[v25],v9[v25])
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        return v0,v9,v5,v6,v12,v7,v4,v13,v3,v8,v2,v1
    end
end)

# block kernel 7
# arguments: ##active#16429_alt#16440 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16413 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16429_in_dense#16442 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16429_alt#16440, ##active#16429_in_dense#16442, #D_bucket#16395, #D_bucket_prev#16396, #active#16429, #bucket#16406, #condition#16413, #delta#16393, #hi#16410, #lo#16409, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1903329933b242fa95ff7f900d30a7c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 8
# arguments: #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16429_alt#16440 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16429_in_dense#16442 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16411 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16408 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16429_alt#16440, ##active#16429_in_dense#16442, #D_bucket#16395, #D_bucket_prev#16396, #active#16429, #bucket#16406, #condition#16413, #delta#16393, #hi#16410, #lo#16409, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v18 = 1
        v19 = 1
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_726aa154c3c74a96ab2abadfa8a104a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v19,v21,v22)
        v11 .= Inf
        for v23 = 1:v15
            v11[v23] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v23],v1[v23]),v1[v23],Inf)
        end
        for v24 = 1:v21
            if !isequal(v11[v24],Inf)
                v0[v24] := v1[v24]
            end
        end
        v12 .= Inf
        for v25 = 1:v21
            if !isequal(v11[v25],Inf)
                for v26 = 1:v18
                    if !isequal((v11[v25] + v2[v26,v25]),Inf)
                        v12[v26] <<min>>= (v11[v25] + v2[v26,v25])
                    end
                end
            end
        end
        for v27 = 1:v22
            v3[v27] <<min>>= v12[v27]
        end
        v1 .= Inf
        for v28 = 1:v19
            v1[v28] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v28] >= v4[]),(v3[v28] < v5[])),v3[v28],Inf)
        end
        v13 .= 0
        for v29 = 1:v16
            v13[] += !isequal(v1[v29],v0[v29])
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v6,v7,v1,v0,v11,v8,v14,v9,v5,v4,v10,v3,v2
    end
end)

# block kernel 9
# arguments: #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16429_alt#16440 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16429_nnz#16445 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16429_use_dense#16443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16429_to_sparse#16444 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16429_alt#16440, ##active#16429_to_sparse#16444, ##active#16429_use_dense#16443, #D_bucket#16395, #D_bucket_prev#16396, #active#16429, #bucket#16406, #delta#16393, #hi#16410, #lo#16409, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_7b8e54463550451e921ee75ba679986e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        v10 .= Inf
        for v21 = 1:v14
            v10[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
        end
        v11 .= 0
        for v22 = 1:v20
            v11[] += !isequal(v10[v22],Inf)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v13,v12,v1,v0,v10,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 10
# arguments: #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16429_use_dense#16443 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16429_alt#16440 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16429_alt#16440, ##active#16429_use_dense#16443, #D_bucket#16395, #D_bucket_prev#16396, #active#16429, #bucket#16406, #delta#16393, #hi#16410, #lo#16409, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_df5211577b2d48d5a85651f552e08736(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v19 = 1:v12
            if !isequal(v0[v19],Inf)
                v11[v19] <<Finch.initwrite(Inf)>>= v0[v19]
            end
        end
        return v11,v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 11
# arguments: #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16429_alt#16440 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16429_alt#16440, #D_bucket#16395, #D_bucket_prev#16396, #active#16429, #bucket#16406, #delta#16393, #hi#16410, #lo#16409, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_fcce09161e574c979986d0e9d9d6c595(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v18 = 1:v11
            if !isequal(ifelse(!isequal(v0[v18],v1[v18]),v1[v18],Inf),Inf)
                v10[v18] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v18],v1[v18]),v1[v18],Inf)
            end
        end
        return v10,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 12
# arguments: ##active#16429_stored#16446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16429_alt#16440 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16429_use_dense#16443 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16429_alt#16440, ##active#16429_use_dense#16443, #D_bucket#16395, #D_bucket_prev#16396, #active#16429, #bucket#16406, #delta#16393, #hi#16410, #lo#16409, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_12508a025a9f404c83ebc6ef60927f58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 13
# arguments: ##active#16429_alt#16440 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16429_use_dense#16443 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16429_alt#16440, ##active#16429_use_dense#16443, #D_bucket#16395, #D_bucket_prev#16396, #active#16429, #bucket#16406, #delta#16393, #hi#16410, #lo#16409, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_3c550347d09c4cd395ac35f88308301c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v19 = 1:v12
            v11[v19] <<Finch.initwrite(Inf)>>= v0[v19]
        end
        return v0,v1,v2,v3,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 14
# arguments: ##active#16429_use_dense#16443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16429_alt#16440 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16429_in_dense#16442 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16429_alt#16440, ##active#16429_in_dense#16442, ##active#16429_use_dense#16443, #D_bucket#16395, #D_bucket_prev#16396, #active#16429, #bucket#16406, #delta#16393, #hi#16410, #lo#16409, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f9fb3052cb934b5f98c16e2380c42671(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 15
# arguments: #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16429_alt#16440 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16429_in_dense#16442 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16411 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16429_alt#16440, ##active#16429_in_dense#16442, #D_bucket_prev#16396, #D_reached#16411, #active#16429, #bucket#16406, #delta#16393, #hi#16410, #lo#16409, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_bd41b7e164c04e26b49615b0b9b950d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
        for v21 = 1:v13
            if !isequal(v0[v21],Inf)
                v2[v21] := v1[v21]
            end
        end
        v12 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                for v23 = 1:v17
                    if !isequal((v0[v22] + v3[v23,v22]),Inf)
                        v12[v23] <<min>>= (v0[v22] + v3[v23,v22])
                    end
                end
            end
        end
        return v4,v5,v2,v12,v0,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 16
# arguments: ##active#16429_alt#16440 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16429_in_dense#16442 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16411 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16429_alt#16440, ##active#16429_in_dense#16442, #D_bucket_prev#16396, #D_reached#16411, #active#16429, #bucket#16406, #delta#16393, #hi#16410, #lo#16409, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_bd3aa59106af4442a3e1775f109203da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
        for v21 = 1:v13
            if !isequal(v0[v21],Inf)
                v2[v21] := v1[v21]
            end
        end
        v12 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                for v23 = 1:v17
                    if !isequal((v0[v22] + v3[v23,v22]),Inf)
                        v12[v23] <<min>>= (v0[v22] + v3[v23,v22])
                    end
                end
            end
        end
        return v0,v4,v2,v12,v5,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16411 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16409 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16410 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16429_alt#16440 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16429_in_dense#16442 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16408 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16429_alt#16440, ##active#16429_in_dense#16442, #D_bucket#16395, #D_bucket_prev#16396, #active#16429, #bucket#16406, #condition#16413, #delta#16393, #hi#16410, #lo#16409, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_410205297e864a0f85a286a12cee3658(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22)
        for v23 = 1:v16
            v0[v23] <<min>>= v1[v23]
        end
        v12 .= Inf
        for v24 = 1:v15
            v12[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v24] >= v2[]),(v0[v24] < v3[])),v0[v24],Inf)
        end
        v13 .= 0
        for v25 = 1:v22
            v13[] += !isequal(v12[v25],v4[v25])
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v5,v6,v12,v4,v7,v8,v14,v9,v3,v2,v10,v0,v11
    end
end)

# block kernel 18
# arguments: ##active#16429_in_dense#16442 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16429_alt#16440 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16429_in_alt#16447 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16429_alt#16440, ##active#16429_in_alt#16447, #active#16429, #bucket#16406, #delta#16393, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b2f38c0eb71c4482954096b477096c1d(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 19
# arguments: ##active#16429_alt#16440 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #active#16429, #bucket#16406, #delta#16393, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_3dafb5d14b7a4858ba39fd12f711972e(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v12 = 1:v7
            v6[v12] <<Finch.initwrite(Inf)>>= v0[v12]
        end
        return v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 20
# arguments: #bucket#16406 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16429 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#16407 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16414 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #active#16429, #bucket#16406, #condition#16414, #delta#16393, #start#16394, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
    Finch.@finch_kernel function kernel_df1bda7677834c498b12d4d8c7b01683(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v0[] += 1
        v6 .= 0
        for v12 = 1:v8
            v6[] += Finch.and((v1[v12] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v12],Inf))
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v4,v0,v7,v3,v2,v1,v5
    end
end)

# block kernel 21
# arguments: #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16416 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16425 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#16402, #G_L#16399, #bucket#16415, #condition#16425, #delta#16393, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_c337b6927e4a48899774764b70f21030(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v4 .= Inf
        for v16 = 1:v9
            for v17 = 1:v10
                if !isequal(ifelse(!((v0[] <= v1[v17,v16])),v1[v17,v16],Inf),Inf)
                    v4[v17,v16] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v1[v17,v16])),v1[v17,v16],Inf)
                end
            end
        end
        v5 .= Inf
        for v18 = 1:v9
            for v19 = 1:v10
                if !isequal(ifelse((v0[] <= v1[v19,v18]),v1[v19,v18],Inf),Inf)
                    v5[v19,v18] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v1[v19,v18]),v1[v19,v18],Inf)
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

# block kernel 22
# arguments: #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16417 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16395, #G_H#16402, #G_L#16399, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_ab1f18b2bd1b4398a012c0a7c0922313(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v17 = 1:v11
            v8[v17] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v17] >= v6[]),(v3[v17] < v7[])),v3[v17],Inf)
        end
        v9 .= 0
        for v18 = 1:v16
            v9[] += !isequal(v8[v18],Inf)
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v8,v4,v5,v1,v10,v2,v7,v6,v0,v3
    end
end)

# block kernel 23
# arguments: #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16437 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #bucket#16415, #delta#16393, #hi#16419, #init_arg#16437, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
    Finch.@finch_kernel function kernel_769ec34306884496af384198cec58100(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        for v18 = 1:v11
            v9[v18] <<Finch.initwrite(Inf)>>= v0[v18]
        end
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v0,v9,v1,v2,v3,v4,v5,v10,v6,v7,v8
    end
end)

# block kernel 24
# arguments: #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16417 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16449 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #init_arg#16449, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = 1
        v17 = 1
        v18 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_57f6c3fdf4f5440b984783a70be85cc0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v23)
        v11 .= Inf
        for v24 = 1:v15
            if !isequal(v0[v24],Inf)
                for v25 = 1:v17
                    if !isequal((v0[v24] + v1[v25,v24]),Inf)
                        v11[v25] <<min>>= (v0[v24] + v1[v25,v24])
                    end
                end
            end
        end
        for v26 = 1:v23
            v2[v26] <<min>>= v11[v26]
        end
        v0 .= Inf
        for v27 = 1:v18
            v0[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v27] >= v3[]),(v2[v27] < v4[])),v2[v27],Inf)
        end
        v12 .= 0
        for v28 = 1:v15
            v12[] += !isequal(v0[v28],v5[v28])
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= finch_size(v6,0)
        return v0,v5,v7,v1,v8,v13,v9,v4,v14,v3,v10,v2
    end
end)

# block kernel 25
# arguments: ##active#16430_alt#16448 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16450 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16430_alt#16448, ##active#16430_in_dense#16450, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ad6969082bff401390620fb58a64bcb2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 26
# arguments: #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16430_alt#16448 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16450 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16417 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16430_alt#16448, ##active#16430_in_dense#16450, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v19 = 1
        v20 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_289103171f694176b90f4f8196fa89f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v24,v25)
        v12 .= Inf
        for v26 = 1:v16
            v12[v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v26],v1[v26]),v1[v26],Inf)
        end
        for v27 = 1:v24
            if !isequal(v12[v27],Inf)
                v0[v27] := v1[v27]
            end
        end
        v13 .= Inf
        for v28 = 1:v24
            if !isequal(v12[v28],Inf)
                for v29 = 1:v19
                    if !isequal((v12[v28] + v2[v29,v28]),Inf)
                        v13[v29] <<min>>= (v12[v28] + v2[v29,v28])
                    end
                end
            end
        end
        for v30 = 1:v25
            v3[v30] <<min>>= v13[v30]
        end
        v1 .= Inf
        for v31 = 1:v20
            v1[v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v31] >= v4[]),(v3[v31] < v5[])),v3[v31],Inf)
        end
        v14 .= 0
        for v32 = 1:v17
            v14[] += !isequal(v1[v32],v0[v32])
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v6,v7,v1,v0,v8,v2,v12,v9,v15,v10,v5,v4,v11,v3
    end
end)

# block kernel 27
# arguments: #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16448 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_nnz#16453 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16430_use_dense#16451 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16430_to_sparse#16452 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16430_alt#16448, ##active#16430_to_sparse#16452, ##active#16430_use_dense#16451, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_56c45315a5224498b1ce041bf03443ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
        v11 .= Inf
        for v24 = 1:v15
            v11[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24],v1[v24]),v1[v24],Inf)
        end
        v12 .= 0
        for v25 = 1:v23
            v12[] += !isequal(v11[v25],Inf)
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > (0.1 * finch_size(v11,0)))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v2,v14,v13,v1,v0,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 28
# arguments: #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_use_dense#16451 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16448 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16430_alt#16448, ##active#16430_use_dense#16451, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_61f051a6053b4d38892f5ead79fbda9d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
            end
        end
        return v12,v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 29
# arguments: #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16448 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16430_alt#16448, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_a2098a2d7fdc49f3abb74d2b4db3c8d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v21 = 1:v12
            if !isequal(ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf),Inf)
                v11[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
            end
        end
        return v11,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 30
# arguments: ##active#16430_stored#16454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16430_alt#16448 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_use_dense#16451 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16430_alt#16448, ##active#16430_use_dense#16451, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f8224986fd2f4371ba700f3e983356f5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 31
# arguments: ##active#16430_alt#16448 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16430_use_dense#16451 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16430_alt#16448, ##active#16430_use_dense#16451, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_214a6a05588245c9bcea74612acef9ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v0,v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 32
# arguments: ##active#16430_use_dense#16451 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16430_alt#16448 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16450 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16430_alt#16448, ##active#16430_in_dense#16450, ##active#16430_use_dense#16451, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_78326a011b654eee99829b6d061ed9bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 33
# arguments: #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16430_alt#16448 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16450 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16430_alt#16448, ##active#16430_in_dense#16450, #D_bucket_prev#16396, #D_reached#16420, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_41e333e73a6748ab9ab72b2f5de987ff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
        for v24 = 1:v14
            if !isequal(v0[v24],Inf)
                v2[v24] := v1[v24]
            end
        end
        v13 .= Inf
        for v25 = 1:v14
            if !isequal(v0[v25],Inf)
                for v26 = 1:v18
                    if !isequal((v0[v25] + v3[v26,v25]),Inf)
                        v13[v26] <<min>>= (v0[v25] + v3[v26,v25])
                    end
                end
            end
        end
        return v4,v5,v2,v13,v6,v3,v0,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 34
# arguments: ##active#16430_alt#16448 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16430_in_dense#16450 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16430_alt#16448, ##active#16430_in_dense#16450, #D_bucket_prev#16396, #D_reached#16420, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_840b2b12c0b643849074c6f58c9da7ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
        for v24 = 1:v14
            if !isequal(v0[v24],Inf)
                v2[v24] := v1[v24]
            end
        end
        v13 .= Inf
        for v25 = 1:v14
            if !isequal(v0[v25],Inf)
                for v26 = 1:v18
                    if !isequal((v0[v25] + v3[v26,v25]),Inf)
                        v13[v26] <<min>>= (v0[v25] + v3[v26,v25])
                    end
                end
            end
        end
        return v0,v4,v2,v13,v5,v3,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 35
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16448 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16450 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16417 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16430_alt#16448, ##active#16430_in_dense#16450, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_7e1896a01d454c90bcdd3c83cefb32cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v25)
        for v26 = 1:v17
            v0[v26] <<min>>= v1[v26]
        end
        v13 .= Inf
        for v27 = 1:v16
            v13[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v27] >= v2[]),(v0[v27] < v3[])),v0[v27],Inf)
        end
        v14 .= 0
        for v28 = 1:v25
            v14[] += !isequal(v13[v28],v4[v28])
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v5,v6,v13,v4,v7,v8,v9,v10,v15,v11,v3,v2,v12,v0
    end
end)

# block kernel 36
# arguments: ##active#16430_in_dense#16450 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_alt#16455 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16430_in_alt#16455, #G_H#16402, #G_L#16399, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_292c50f37ab244fb99a37d3910685334(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 37
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16438 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16395_prev#16431, #D_bucket#16395, #G_H#16402, #G_L#16399, #bucket#16415, #delta#16393, #init_arg#16438, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_6a8b358e350e4564b03c3bec3fa17b0b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v8 .= Inf
        for v18 = 1:v11
            v8[v18] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v18] >= v1[]),(v0[v18] < v2[])),v0[v18],Inf)
        end
        v9 .= Inf
        for v19 = 1:v16
            v9[v19] <<Finch.initwrite(Inf)>>= v8[v19]
        end
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v8,0)
        return v9,v8,v3,v4,v5,v6,v10,v7,v0
    end
end)

# block kernel 38
# arguments: #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16422 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#16416 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16425 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16436 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16395_prev#16431, #G_H#16402, #G_L#16399, #active#16432, #bucket#16415, #condition#16425, #delta#16393, #init_arg#16436, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = 1
        v15 = 1
        v16 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_b130bbc665d2497fb544237e9aaec34f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v21)
        v9 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                for v23 = 1:v15
                    if !isequal((v0[v22] + v1[v23,v22]),Inf)
                        v9[v23] <<min>>= (v0[v22] + v1[v23,v22])
                    end
                end
            end
        end
        for v24 = 1:v21
            v2[v24] <<min>>= v9[v24]
        end
        v3[] += 1
        v10 .= 0
        for v25 = 1:v16
            v10[] += Finch.and((v2[v25] >= (v4[] + (v3[] * v5[]))),!isequal(v2[v25],Inf))
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v6,v1,v7,v8,v3,v11,v5,v12,v4,v2
    end
end)

# block kernel 39
# arguments: #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16425 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16465 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16395_prev#16431, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #condition#16425, #delta#16393, #init_arg#16465, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_687038c7b81540fda74c505ecf137938(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 40
# arguments: ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16425 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #condition#16425, #delta#16393, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_eb13b676fd4a462a9798368f759f6238(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 41
# arguments: #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16417 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_be7cacd876494273bca49028ad0ed0e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        for v24 = 1:v15
            v12[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v24] >= v10[]),(v3[v24] < v11[])),v3[v24],Inf)
        end
        v13 .= 0
        for v25 = 1:v23
            v13[] += !isequal(v12[v25],Inf)
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v5,v6,v12,v7,v8,v9,v1,v14,v2,v11,v10,v0,v3
    end
end)

# block kernel 42
# arguments: #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16417 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16457 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #init_arg#16457, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = 1
        v20 = 1
        v21 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_a70eed6fa86546e58793a678b6345b9b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v21,v27,v28)
        v14 .= Inf
        for v29 = 1:v27
            if !isequal(v13[v29],Inf)
                for v30 = 1:v20
                    if !isequal((v13[v29] + v1[v30,v29]),Inf)
                        v14[v30] <<min>>= (v13[v29] + v1[v30,v29])
                    end
                end
            end
        end
        for v31 = 1:v28
            v2[v31] <<min>>= v14[v31]
        end
        v0 .= Inf
        for v32 = 1:v21
            v0[v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v32] >= v3[]),(v2[v32] < v4[])),v2[v32],Inf)
        end
        v15 .= 0
        for v33 = 1:v18
            v15[] += !isequal(v0[v33],v13[v33])
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        return v6,v7,v8,v0,v13,v9,v1,v5,v10,v16,v11,v4,v17,v3,v12,v2
    end
end)

# block kernel 43
# arguments: ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16458 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_in_dense#16458, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c642cf86b60d4759aee4cba2dcaf2bc6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 44
# arguments: #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16417 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_in_dense#16458, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v22 = 1
        v23 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_29be3a24d5274a5e9b456e731ec63918(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v29,v30)
        v15 .= Inf
        for v31 = 1:v19
            v15[v31] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31],v1[v31]),v1[v31],Inf)
        end
        for v32 = 1:v29
            if !isequal(v15[v32],Inf)
                v0[v32] := v1[v32]
            end
        end
        v16 .= Inf
        for v33 = 1:v29
            if !isequal(v15[v33],Inf)
                for v34 = 1:v22
                    if !isequal((v15[v33] + v2[v34,v33]),Inf)
                        v16[v34] <<min>>= (v15[v33] + v2[v34,v33])
                    end
                end
            end
        end
        for v35 = 1:v30
            v3[v35] <<min>>= v16[v35]
        end
        v1 .= Inf
        for v36 = 1:v23
            v1[v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v36] >= v4[]),(v3[v36] < v5[])),v3[v36],Inf)
        end
        v17 .= 0
        for v37 = 1:v20
            v17[] += !isequal(v1[v37],v0[v37])
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v6,v7,v8,v9,v10,v1,v0,v11,v2,v15,v12,v18,v13,v5,v4,v14,v3
    end
end)

# block kernel 45
# arguments: #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_nnz#16461 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16430_use_dense#16459 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16430_to_sparse#16460 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_to_sparse#16460, ##active#16430_use_dense#16459, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_0c65141bd5b144feab68e84eb170eaa8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v28)
        v14 .= Inf
        for v29 = 1:v18
            v14[v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v29],v1[v29]),v1[v29],Inf)
        end
        v15 .= 0
        for v30 = 1:v28
            v15[] += !isequal(v14[v30],Inf)
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > (0.1 * finch_size(v14,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v17,v16,v4,v5,v1,v0,v6,v7,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 46
# arguments: #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_use_dense#16459 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_use_dense#16459, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_1e7ff92086c34d5289936f0d19714ee4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v27 = 1:v16
            if !isequal(v0[v27],Inf)
                v15[v27] <<Finch.initwrite(Inf)>>= v0[v27]
            end
        end
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 47
# arguments: #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_1294963fdc98496e862e5cb0420d2a83(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= Inf
        for v26 = 1:v15
            if !isequal(ifelse(!isequal(v0[v26],v1[v26]),v1[v26],Inf),Inf)
                v14[v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v26],v1[v26]),v1[v26],Inf)
            end
        end
        return v2,v14,v3,v4,v1,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 48
# arguments: ##active#16430_stored#16462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_use_dense#16459 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_use_dense#16459, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a225fd28187d4bcc95214c4114fdf226(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 49
# arguments: ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_use_dense#16459 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_use_dense#16459, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_fcf8a3add9544092bb59ace0beab1b0a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v27 = 1:v16
            v15[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 50
# arguments: ##active#16430_use_dense#16459 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16458 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_in_dense#16458, ##active#16430_use_dense#16459, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_edad81e95aab4aae8e4315a1f78cc9a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 51
# arguments: #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_in_dense#16458, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket_prev#16396, #D_reached#16420, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_44f6f57d4c2f415aa738fa0ff4f0fc88(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
        for v29 = 1:v17
            if !isequal(v0[v29],Inf)
                v2[v29] := v1[v29]
            end
        end
        v16 .= Inf
        for v30 = 1:v17
            if !isequal(v0[v30],Inf)
                for v31 = 1:v21
                    if !isequal((v0[v30] + v3[v31,v30]),Inf)
                        v16[v31] <<min>>= (v0[v30] + v3[v31,v30])
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v2,v16,v9,v3,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 52
# arguments: ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_in_dense#16458, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket_prev#16396, #D_reached#16420, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_5800d1d9da5a4c8da3aa8db0af781661(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
        for v29 = 1:v17
            if !isequal(v0[v29],Inf)
                v2[v29] := v1[v29]
            end
        end
        v16 .= Inf
        for v30 = 1:v17
            if !isequal(v0[v30],Inf)
                for v31 = 1:v21
                    if !isequal((v0[v30] + v3[v31,v30]),Inf)
                        v16[v31] <<min>>= (v0[v30] + v3[v31,v30])
                    end
                end
            end
        end
        return v4,v0,v5,v6,v7,v2,v16,v8,v3,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 53
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16417 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_in_dense#16458, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_f99944d97a764e3fb39372771f38370a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v30)
        for v31 = 1:v20
            v0[v31] <<min>>= v1[v31]
        end
        v16 .= Inf
        for v32 = 1:v19
            v16[v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v32] >= v2[]),(v0[v32] < v3[])),v0[v32],Inf)
        end
        v17 .= 0
        for v33 = 1:v30
            v17[] += !isequal(v16[v33],v4[v33])
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v5,v6,v7,v8,v9,v16,v4,v10,v11,v12,v13,v18,v14,v3,v2,v15,v0
    end
end)

# block kernel 54
# arguments: ##active#16430_in_dense#16458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_alt#16463 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_in_alt#16463, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c835651264644f3799059afbbacb7a82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 55
# arguments: ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #G_H#16402, #G_L#16399, #active#16430, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_44bdfc72460344b0b406213d0d8f8253(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 56
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16422 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#16416 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16425 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #condition#16425, #delta#16393, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v20 = 1
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_736392b7bea34b16a887dcf5185c60db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v26,v27)
        v12 .= Inf
        for v28 = 1:v17
            v12[v28] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v28] >= v1[]),(v0[v28] < v2[])),v0[v28],Inf)
        end
        v13 .= Inf
        for v29 = 1:v18
            v13[v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v3[v29],v12[v29]),v12[v29],Inf)
        end
        for v30 = 1:v26
            if !isequal(v13[v30],Inf)
                v3[v30] := v12[v30]
            end
        end
        v14 .= Inf
        for v31 = 1:v26
            if !isequal(v13[v31],Inf)
                for v32 = 1:v20
                    if !isequal((v13[v31] + v4[v32,v31]),Inf)
                        v14[v32] <<min>>= (v13[v31] + v4[v32,v31])
                    end
                end
            end
        end
        for v33 = 1:v27
            v0[v33] <<min>>= v14[v33]
        end
        v5[] += 1
        v15 .= 0
        for v34 = 1:v17
            v15[] += Finch.and((v0[v34] >= (v6[] + (v5[] * v7[]))),!isequal(v0[v34],Inf))
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v3,v8,v9,v4,v10,v11,v13,v5,v16,v7,v6,v0
    end
end)

# block kernel 57
# arguments: #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16417 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_3a40d7c6ad2e4b8c909d5c9724aa7b60(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25)
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v13 .= Inf
        for v26 = 1:v16
            v13[v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v26] >= v11[]),(v3[v26] < v12[])),v3[v26],Inf)
        end
        v14 .= 0
        for v27 = 1:v25
            v14[] += !isequal(v13[v27],Inf)
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v4,v5,v6,v13,v7,v8,v9,v10,v1,v15,v2,v12,v11,v0,v3
    end
end)

# block kernel 58
# arguments: #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16417 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16457 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #init_arg#16457, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = 1
        v21 = 1
        v22 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_009862e852d34632b360b038d58ca0b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v22,v29,v30)
        v15 .= Inf
        for v31 = 1:v29
            if !isequal(v14[v31],Inf)
                for v32 = 1:v21
                    if !isequal((v14[v31] + v1[v32,v31]),Inf)
                        v15[v32] <<min>>= (v14[v31] + v1[v32,v31])
                    end
                end
            end
        end
        for v33 = 1:v30
            v2[v33] <<min>>= v15[v33]
        end
        v0 .= Inf
        for v34 = 1:v22
            v0[v34] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v34] >= v3[]),(v2[v34] < v4[])),v2[v34],Inf)
        end
        v16 .= 0
        for v35 = 1:v19
            v16[] += !isequal(v0[v35],v14[v35])
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        v18 .= 0
        v18[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        return v6,v7,v8,v0,v14,v9,v1,v5,v10,v11,v17,v12,v4,v18,v3,v13,v2
    end
end)

# block kernel 59
# arguments: ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16458 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_in_dense#16458, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bca3f6e106534bdf8189ab6787a1757e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= true
        return v0,v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 60
# arguments: #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16417 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_in_dense#16458, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v23 = 1
        v24 = 1
        v31 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_4a38625507294023af5ac405a26ab123(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v24,v31,v32)
        v16 .= Inf
        for v33 = 1:v20
            v16[v33] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v33],v1[v33]),v1[v33],Inf)
        end
        for v34 = 1:v31
            if !isequal(v16[v34],Inf)
                v0[v34] := v1[v34]
            end
        end
        v17 .= Inf
        for v35 = 1:v31
            if !isequal(v16[v35],Inf)
                for v36 = 1:v23
                    if !isequal((v16[v35] + v2[v36,v35]),Inf)
                        v17[v36] <<min>>= (v16[v35] + v2[v36,v35])
                    end
                end
            end
        end
        for v37 = 1:v32
            v3[v37] <<min>>= v17[v37]
        end
        v1 .= Inf
        for v38 = 1:v24
            v1[v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v38] >= v4[]),(v3[v38] < v5[])),v3[v38],Inf)
        end
        v18 .= 0
        for v39 = 1:v21
            v18[] += !isequal(v1[v39],v0[v39])
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v6,v7,v8,v9,v10,v1,v0,v11,v2,v16,v12,v13,v19,v14,v5,v4,v15,v3
    end
end)

# block kernel 61
# arguments: #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_nnz#16461 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16430_use_dense#16459 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16430_to_sparse#16460 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_to_sparse#16460, ##active#16430_use_dense#16459, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_4c4287348db845a69532d3458498e4eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30)
        v15 .= Inf
        for v31 = 1:v19
            v15[v31] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31],v1[v31]),v1[v31],Inf)
        end
        v16 .= 0
        for v32 = 1:v30
            v16[] += !isequal(v15[v32],Inf)
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * finch_size(v15,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v18,v17,v4,v5,v1,v0,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 62
# arguments: #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_use_dense#16459 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_use_dense#16459, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_4ce4336ecd4a4cecbe7c8dd5a3d66485(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v29 = 1:v17
            if !isequal(v0[v29],Inf)
                v16[v29] <<Finch.initwrite(Inf)>>= v0[v29]
            end
        end
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 63
# arguments: #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_972722373ee248d2b7d6653985763874(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v28 = 1:v16
            if !isequal(ifelse(!isequal(v0[v28],v1[v28]),v1[v28],Inf),Inf)
                v15[v28] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v28],v1[v28]),v1[v28],Inf)
            end
        end
        return v2,v15,v3,v4,v1,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 64
# arguments: ##active#16430_stored#16462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_use_dense#16459 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_use_dense#16459, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_273b24b3c4104fde8bb67899781d06a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 65
# arguments: ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_use_dense#16459 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_use_dense#16459, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = 1
    Finch.@finch_kernel function kernel_7b6d148abd634629ba7a6c9d0b099dc4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v29 = 1:v17
            v16[v29] <<Finch.initwrite(Inf)>>= v0[v29]
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 66
# arguments: ##active#16430_use_dense#16459 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16458 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_in_dense#16458, ##active#16430_use_dense#16459, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fdb4ab1bec0746b3830749531312e47c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 67
# arguments: #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_in_dense#16458, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket_prev#16396, #D_reached#16420, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_c65fd5eff2d74d8f93bdaddb811c3d0d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        for v31 = 1:v18
            if !isequal(v0[v31],Inf)
                v2[v31] := v1[v31]
            end
        end
        v17 .= Inf
        for v32 = 1:v18
            if !isequal(v0[v32],Inf)
                for v33 = 1:v22
                    if !isequal((v0[v32] + v3[v33,v32]),Inf)
                        v17[v33] <<min>>= (v0[v32] + v3[v33,v32])
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v2,v17,v9,v3,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 68
# arguments: ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_in_dense#16458, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket_prev#16396, #D_reached#16420, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_2763a6c6c2914790a56428c254055bd1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        for v31 = 1:v18
            if !isequal(v0[v31],Inf)
                v2[v31] := v1[v31]
            end
        end
        v17 .= Inf
        for v32 = 1:v18
            if !isequal(v0[v32],Inf)
                for v33 = 1:v22
                    if !isequal((v0[v32] + v3[v33,v32]),Inf)
                        v17[v33] <<min>>= (v0[v32] + v3[v33,v32])
                    end
                end
            end
        end
        return v4,v0,v5,v6,v7,v2,v17,v8,v3,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 69
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16420 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_dense#16458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16417 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16424 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_in_dense#16458, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #D_bucket_prev#16396, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #condition#16424, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_5fc176cc8c8b4d999c828e5ad87db4a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v32)
        for v33 = 1:v21
            v0[v33] <<min>>= v1[v33]
        end
        v17 .= Inf
        for v34 = 1:v20
            v17[v34] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v34] >= v2[]),(v0[v34] < v3[])),v0[v34],Inf)
        end
        v18 .= 0
        for v35 = 1:v32
            v18[] += !isequal(v17[v35],v4[v35])
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v5,v6,v7,v8,v9,v17,v4,v10,v11,v12,v13,v14,v19,v15,v3,v2,v16,v0
    end
end)

# block kernel 70
# arguments: ##active#16430_in_dense#16458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16430_in_alt#16463 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16430_alt#16456, ##active#16430_in_alt#16463, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2a52652df5344447896d040666000521(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 71
# arguments: ##active#16430_alt#16456 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #hi#16419, #lo#16418, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_3a41be8032124778848615be87edb710(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(Inf)>>= v0[v24]
        end
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 72
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_bucket#16395, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = 1
    Finch.@finch_kernel function kernel_e0afd3204a774efc99b74c49cf9be65c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v24] >= v1[]),(v0[v24] < v2[])),v0[v24],Inf)
        end
        return v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v0
    end
end)

# block kernel 73
# arguments: ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_nnz#16469 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16432_use_dense#16467 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16432_to_sparse#16468 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_to_sparse#16468, ##active#16432_use_dense#16467, #D_bucket#16395, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_fee9327d2fce40aab9a533b030008610(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v23)
        v10 .= Inf
        for v24 = 1:v14
            v10[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24],v1[v24]),v1[v24],Inf)
        end
        v11 .= 0
        for v25 = 1:v23
            v11[] += !isequal(v10[v25],Inf)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v2,v13,v12,v1,v3,v4,v5,v10,v6,v7,v8,v9
    end
end)

# block kernel 74
# arguments: #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_use_dense#16467 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_use_dense#16467, #D_bucket#16395, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_3c4e342100d74beead937d1aca51f50b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v22 = 1:v12
            if !isequal(v0[v22],Inf)
                v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
            end
        end
        return v1,v11,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10
    end
end)

# block kernel 75
# arguments: ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, #D_bucket#16395, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_45a6f55cb4754592850c90dde7d2b095(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v21 = 1:v11
            if !isequal(ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf),Inf)
                v10[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
            end
        end
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 76
# arguments: ##active#16432_stored#16470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_use_dense#16467 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_use_dense#16467, #D_bucket#16395, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a15fd95f55be4f3694708cebf365941d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 77
# arguments: ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_use_dense#16467 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_use_dense#16467, #D_bucket#16395, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_fe518edd9d494d44b0b2144707fb69b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v22 = 1:v12
            v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v0,v2,v3,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 78
# arguments: ##active#16432_use_dense#16467 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_in_dense#16466, ##active#16432_use_dense#16467, #D_bucket#16395, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d4612a995fe54227a2d519c30a7ed664(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 79
# arguments: #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16422 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_reached_heavy#16422, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_695738a004364873881c840e24dde807(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
        for v24 = 1:v13
            if !isequal(v0[v24],Inf)
                v2[v24] := v1[v24]
            end
        end
        v12 .= Inf
        for v25 = 1:v13
            if !isequal(v0[v25],Inf)
                for v26 = 1:v17
                    if !isequal((v0[v25] + v3[v26,v25]),Inf)
                        v12[v26] <<min>>= (v0[v25] + v3[v26,v25])
                    end
                end
            end
        end
        return v2,v4,v5,v12,v3,v6,v7,v0,v8,v9,v10,v11
    end
end)

# block kernel 80
# arguments: ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16422 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #D_reached_heavy#16422, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #delta#16393, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_1597ead456a040f7b483a1865adcc267(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
        for v24 = 1:v13
            if !isequal(v0[v24],Inf)
                v2[v24] := v1[v24]
            end
        end
        v12 .= Inf
        for v25 = 1:v13
            if !isequal(v0[v25],Inf)
                for v26 = 1:v17
                    if !isequal((v0[v25] + v3[v26,v25]),Inf)
                        v12[v26] <<min>>= (v0[v25] + v3[v26,v25])
                    end
                end
            end
        end
        return v2,v0,v4,v12,v3,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 81
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16422 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#16415 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16394 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16395_prev#16431 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_alt#16464 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16402 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16399 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16430 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#16416 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16425 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16395_prev#16431, ##active#16432_alt#16464, ##active#16432_in_dense#16466, #G_H#16402, #G_L#16399, #active#16430, #active#16432, #bucket#16415, #condition#16425, #delta#16393, #start#16394, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_daf748683bb14982877f3f52b08fae52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v24 = 1:v15
            v0[v24] <<min>>= v1[v24]
        end
        v2[] += 1
        v12 .= 0
        for v25 = 1:v14
            v12[] += Finch.and((v0[v25] >= (v3[] + (v2[] * v4[]))),!isequal(v0[v25],Inf))
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        return v5,v6,v7,v8,v9,v10,v11,v2,v13,v4,v3,v0
    end
end)

# block kernel 82
# arguments: ##active#16432_in_dense#16466 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16432_in_alt#16471 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16432_in_alt#16471, D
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

# block kernel 83
# arguments: ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16526 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16434_nnz#16477, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #changed#16526, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a043cbbb999b4869b9495a909156abac(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v6,v4,v5
    end
end)

# block kernel 84
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16439 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#16434_nnz#16477, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #D_prev#16433, #init_arg#16439, D, G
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

# block kernel 85
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16434 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16473 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#16434_nnz#16477, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #D_prev#16433, #init_arg#16473, D, G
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

# block kernel 86
# arguments: ##active#16434_alt#16472 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16434_in_dense#16474 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#16506 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16434_alt#16472, ##active#16434_in_dense#16474, ##active#16434_nnz#16477, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #D_prev#16433, #changed#16506, D, G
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

# block kernel 87
# arguments: #D_prev#16433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16434_alt#16472 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16434_in_dense#16474 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16434 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#16480 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16434_alt#16472, ##active#16434_in_dense#16474, ##active#16434_nnz#16477, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #D_prev#16433, #active#16434, #changed#16480, D, D_new, G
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

# block kernel 88
# arguments: ##active#16434_alt#16472 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16434_in_dense#16474 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16434 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#16434_alt#16472_prev#16481 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#16434_in_dense#16474_prev#16484 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_nnz#16477_prev#16486 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#16434_stored#16478_prev#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#16434_to_sparse#16476_prev#16490 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_use_dense#16475_prev#16492 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#16433_prev#16494 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_prev#16497 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#16503 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ###active#16434_alt#16472_prev#16481, ###active#16434_in_dense#16474_prev#16484, ###active#16434_nnz#16477_prev#16486, ###active#16434_stored#16478_prev#16488, ###active#16434_to_sparse#16476_prev#16490, ###active#16434_use_dense#16475_prev#16492, ##D_prev#16433_prev#16494, ##active#16434_alt#16472, ##active#16434_in_dense#16474, ##active#16434_nnz#16477, ##active#16434_prev#16497, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, #D_new_prev#16503, #D_prev#16433, #D_prev#16500, #active#16434, D, G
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

# block kernel 89
# arguments: #D_prev#16433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###active#16434_alt#16472_prev#16481 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#16434_in_dense#16474_prev#16484 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_nnz#16477_prev#16486 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#16434_stored#16478_prev#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#16434_to_sparse#16476_prev#16490 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_use_dense#16475_prev#16492 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#16433_prev#16494 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_alt#16472 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16434_prev#16497 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#16503 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16434 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#16434_alt#16472_prev#16481, ###active#16434_in_dense#16474_prev#16484, ###active#16434_nnz#16477_prev#16486, ###active#16434_stored#16478_prev#16488, ###active#16434_to_sparse#16476_prev#16490, ###active#16434_use_dense#16475_prev#16492, ##D_prev#16433_prev#16494, ##active#16434_alt#16472, ##active#16434_nnz#16477, ##active#16434_prev#16497, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #D_new_prev#16503, #D_prev#16433, #D_prev#16500, #active#16434, D, G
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

# block kernel 90
# arguments: #active#16434 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###active#16434_alt#16472_prev#16481 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#16434_in_dense#16474_prev#16484 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_nnz#16477_prev#16486 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#16434_stored#16478_prev#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#16434_to_sparse#16476_prev#16490 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_use_dense#16475_prev#16492 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#16433_prev#16494 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_prev#16497 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#16503 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16434_alt#16472 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###active#16434_alt#16472_prev#16481, ###active#16434_in_dense#16474_prev#16484, ###active#16434_nnz#16477_prev#16486, ###active#16434_stored#16478_prev#16488, ###active#16434_to_sparse#16476_prev#16490, ###active#16434_use_dense#16475_prev#16492, ##D_prev#16433_prev#16494, ##active#16434_alt#16472, ##active#16434_nnz#16477, ##active#16434_prev#16497, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #D_new_prev#16503, #D_prev#16433, #D_prev#16500, #active#16434, D, G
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

# block kernel 91
# arguments: #D_prev#16433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###active#16434_alt#16472_prev#16481 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#16434_in_dense#16474_prev#16484 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_nnz#16477_prev#16486 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#16434_stored#16478_prev#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#16434_to_sparse#16476_prev#16490 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_use_dense#16475_prev#16492 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#16433_prev#16494 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_prev#16497 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#16503 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16434 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16434_alt#16472 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###active#16434_alt#16472_prev#16481, ###active#16434_in_dense#16474_prev#16484, ###active#16434_nnz#16477_prev#16486, ###active#16434_stored#16478_prev#16488, ###active#16434_to_sparse#16476_prev#16490, ###active#16434_use_dense#16475_prev#16492, ##D_prev#16433_prev#16494, ##active#16434_alt#16472, ##active#16434_nnz#16477, ##active#16434_prev#16497, ##active#16434_to_sparse#16476, #D_new_prev#16503, #D_prev#16433, #D_prev#16500, #active#16434, D, G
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

# block kernel 92
# arguments: ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_alt#16472 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#16434_alt#16472_prev#16481 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#16434_in_dense#16474_prev#16484 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_nnz#16477_prev#16486 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#16434_stored#16478_prev#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#16434_to_sparse#16476_prev#16490 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_use_dense#16475_prev#16492 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#16433_prev#16494 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_prev#16497 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#16503 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16434 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#16434_alt#16472_prev#16481, ###active#16434_in_dense#16474_prev#16484, ###active#16434_nnz#16477_prev#16486, ###active#16434_stored#16478_prev#16488, ###active#16434_to_sparse#16476_prev#16490, ###active#16434_use_dense#16475_prev#16492, ##D_prev#16433_prev#16494, ##active#16434_alt#16472, ##active#16434_nnz#16477, ##active#16434_prev#16497, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #D_new_prev#16503, #D_prev#16433, #D_prev#16500, #active#16434, D, G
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

# block kernel 93
# arguments: ##active#16434_alt#16472 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#16434_alt#16472_prev#16481 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#16434_in_dense#16474_prev#16484 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_nnz#16477_prev#16486 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#16434_stored#16478_prev#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#16434_to_sparse#16476_prev#16490 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_use_dense#16475_prev#16492 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#16433_prev#16494 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_prev#16497 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#16503 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16434 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ###active#16434_alt#16472_prev#16481, ###active#16434_in_dense#16474_prev#16484, ###active#16434_nnz#16477_prev#16486, ###active#16434_stored#16478_prev#16488, ###active#16434_to_sparse#16476_prev#16490, ###active#16434_use_dense#16475_prev#16492, ##D_prev#16433_prev#16494, ##active#16434_alt#16472, ##active#16434_nnz#16477, ##active#16434_prev#16497, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #D_new_prev#16503, #D_prev#16433, #D_prev#16500, #active#16434, D, G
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

# block kernel 94
# arguments: ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_alt#16472_prev#16481 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#16434_in_dense#16474_prev#16484 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_nnz#16477_prev#16486 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#16434_stored#16478_prev#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#16434_to_sparse#16476_prev#16490 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_use_dense#16475_prev#16492 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#16433_prev#16494 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_alt#16472 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_prev#16497 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#16503 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16434 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16434_in_dense#16474 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#16434_alt#16472_prev#16481, ###active#16434_in_dense#16474_prev#16484, ###active#16434_nnz#16477_prev#16486, ###active#16434_stored#16478_prev#16488, ###active#16434_to_sparse#16476_prev#16490, ###active#16434_use_dense#16475_prev#16492, ##D_prev#16433_prev#16494, ##active#16434_alt#16472, ##active#16434_in_dense#16474, ##active#16434_nnz#16477, ##active#16434_prev#16497, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #D_new_prev#16503, #D_prev#16433, #D_prev#16500, #active#16434, D, G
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

# block kernel 95
# arguments: #active#16434 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#16434_alt#16472_prev#16481 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#16434_in_dense#16474_prev#16484 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_nnz#16477_prev#16486 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#16434_stored#16478_prev#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#16434_to_sparse#16476_prev#16490 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_use_dense#16475_prev#16492 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#16433_prev#16494 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_alt#16472 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16434_in_dense#16474 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_prev#16497 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#16503 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ###active#16434_alt#16472_prev#16481, ###active#16434_in_dense#16474_prev#16484, ###active#16434_nnz#16477_prev#16486, ###active#16434_stored#16478_prev#16488, ###active#16434_to_sparse#16476_prev#16490, ###active#16434_use_dense#16475_prev#16492, ##D_prev#16433_prev#16494, ##active#16434_alt#16472, ##active#16434_in_dense#16474, ##active#16434_nnz#16477, ##active#16434_prev#16497, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #D_new_prev#16503, #D_prev#16433, #D_prev#16500, #active#16434, D, D_new, G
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

# block kernel 96
# arguments: ##active#16434_alt#16472 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#16434_alt#16472_prev#16481 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#16434_in_dense#16474_prev#16484 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_nnz#16477_prev#16486 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#16434_stored#16478_prev#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#16434_to_sparse#16476_prev#16490 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_use_dense#16475_prev#16492 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#16433_prev#16494 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_in_dense#16474 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_prev#16497 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#16503 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16434 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ###active#16434_alt#16472_prev#16481, ###active#16434_in_dense#16474_prev#16484, ###active#16434_nnz#16477_prev#16486, ###active#16434_stored#16478_prev#16488, ###active#16434_to_sparse#16476_prev#16490, ###active#16434_use_dense#16475_prev#16492, ##D_prev#16433_prev#16494, ##active#16434_alt#16472, ##active#16434_in_dense#16474, ##active#16434_nnz#16477, ##active#16434_prev#16497, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #D_new_prev#16503, #D_prev#16433, #D_prev#16500, #active#16434, D, D_new, G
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

# block kernel 97
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_alt#16472 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#16434_alt#16472_prev#16481 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16434_in_dense#16474 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_in_dense#16474_prev#16484 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_nnz#16477 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#16434_nnz#16477_prev#16486 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16434_stored#16478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#16434_stored#16478_prev#16488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16434_to_sparse#16476 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_to_sparse#16476_prev#16490 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_use_dense#16475 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_use_dense#16475_prev#16492 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16433_prev#16494 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16434 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_prev#16497 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#16503 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#16434_alt#16472_changed#16483 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_in_dense#16474_changed#16485 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_nnz#16477_changed#16487 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_stored#16478_changed#16489 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_to_sparse#16476_changed#16491 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#16434_use_dense#16475_changed#16493 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#16433_changed#16496 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16434_changed#16499 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#16502 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#16505 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#16480 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16434_alt#16472, ##active#16434_in_dense#16474, ##active#16434_nnz#16477, ##active#16434_stored#16478, ##active#16434_to_sparse#16476, ##active#16434_use_dense#16475, #D_prev#16433, #active#16434, #changed#16480, D, D_new, G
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

# block kernel 98
# arguments: ##active#16434_in_dense#16474 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16434_in_alt#16479 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16434_in_alt#16479, D
# reuses kernel_6fb38a019e624b3fb6519d148a429eea

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, fill(Bool(true), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, fill(Float64(Inf), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function sssp(G, source)
    local _init_arg_16391, __active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, D, _ok_16427, _condition_16428, _delta_16393, _start_16394, _init_arg_16397, _D_bucket_16395, _ok_16405, _condition_16426, _bucket_16406, _remaining_16407, _condition_16414, _init_arg_16435, _active_16429, _lo_16409, _hi_16410, _count_16408, _condition_16413, _D_bucket_prev_16396, _D_reached_16411, _init_arg_16441, __active_16429_alt_16440, __active_16429_in_dense_16442, __active_16429_nnz_16445, __active_16429_use_dense_16443, __active_16429_to_sparse_16444, __active_16429_stored_16446, __active_16429_in_alt_16447, _G_L_16399, _G_H_16402, _bucket_16415, _remaining_16416, _condition_16425, _lo_16418, _hi_16419, _count_16417, _condition_16424, _init_arg_16437, _active_16430, _D_reached_16420, _init_arg_16449, __active_16430_alt_16448, __active_16430_in_dense_16450, __active_16430_nnz_16453, __active_16430_use_dense_16451, __active_16430_to_sparse_16452, __active_16430_stored_16454, __active_16430_in_alt_16455, __D_bucket_16395_prev_16431, _init_arg_16438, _active_16432, _D_reached_heavy_16422, _init_arg_16436, _init_arg_16465, __active_16432_alt_16464, __active_16432_in_dense_16466, _init_arg_16457, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16430_nnz_16461, __active_16430_use_dense_16459, __active_16430_to_sparse_16460, __active_16430_stored_16462, __active_16430_in_alt_16463, __active_16432_nnz_16469, __active_16432_use_dense_16467, __active_16432_to_sparse_16468, __active_16432_stored_16470, __active_16432_in_alt_16471, _changed_16526, _D_prev_16433, _init_arg_16439, _active_16434, D_new, _init_arg_16473, __active_16434_alt_16472, __active_16434_in_dense_16474, _changed_16506, _changed_16480, ___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_prev_16497, _D_prev_16500, _D_new_prev_16503, ___active_16434_alt_16472_changed_16483, ___active_16434_in_dense_16474_changed_16485, ___active_16434_nnz_16477_changed_16487, ___active_16434_stored_16478_changed_16489, ___active_16434_to_sparse_16476_changed_16491, ___active_16434_use_dense_16475_changed_16493, __D_prev_16433_changed_16496, __active_16434_changed_16499, _D_changed_16502, _D_new_changed_16505, __active_16434_in_alt_16479
    glam_args = (G, source, )
    _init_arg_16391 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _init_arg_16391, G, source, ) = kernel_0c56c53f8c7d425281a9c4ec4798fcdb(G, __active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, source, _init_arg_16391)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16391[]))), Int(_init_arg_16391[])))
    _init_arg_16391 = glam_release!(_init_arg_16391, glam_args)
    _ok_16427 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_16428 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _condition_16428, D, G, ) = kernel_68a99c47c1e043afb623e542b17fa8ed(D, source, G, __active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _ok_16427, _condition_16428, finch_size(G, 0), finch_size(G, 1))
    _ok_16427 = glam_release!(_ok_16427, glam_args)
    if _condition_16428[]
        _condition_16428 = glam_release!(_condition_16428, glam_args)
        _delta_16393 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_16394 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_16397 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_16393, _init_arg_16397, _start_16394, D, G, ) = kernel_f5febd6deb4d4845962cc7587116a1b2(D, G, _delta_16393, _start_16394, _init_arg_16397, finch_size(D, 0))
        _D_bucket_16395 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16397[]))), Int(_init_arg_16397[])))
        _init_arg_16397 = glam_release!(_init_arg_16397, glam_args)
        _ok_16405 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_16426 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_16395, _condition_16426, _delta_16393, _start_16394, D, G, ) = kernel_84d370e70f4a4393934234a791bafae2(G, _delta_16393, _D_bucket_16395, _start_16394, D, _ok_16405, _condition_16426, finch_size(G, 0), finch_size(G, 1))
        _ok_16405 = glam_release!(_ok_16405, glam_args)
        if _condition_16426[]
            _condition_16426 = glam_release!(_condition_16426, glam_args)
            _bucket_16406 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_16407 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_16414 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_16435 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_bucket_16406, _condition_16414, _delta_16393, _init_arg_16435, _start_16394, D, G, ) = kernel_ea6ffbccfcb44128bc3aaad69e1a2257(_D_bucket_16395, _delta_16393, _start_16394, D, G, _bucket_16406, _remaining_16407, _condition_16414, _init_arg_16435)
            _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
            _remaining_16407 = glam_release!(_remaining_16407, glam_args)
            _active_16429 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16435[]))), Int(_init_arg_16435[])))
            _init_arg_16435 = glam_release!(_init_arg_16435, glam_args)
            while _condition_16414[]
                _condition_16414 = glam_release!(_condition_16414, glam_args)
                _lo_16409 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16410 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_16408 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_16395, _active_16429, _bucket_16406, _condition_16413, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, ) = kernel_10dbe2b6142a45fca02ceaa373371442(_start_16394, _bucket_16406, _delta_16393, D, _active_16429, G, _lo_16409, _hi_16410, _D_bucket_16395, _count_16408, _condition_16413, finch_size(D, 0), finch_size(_D_bucket_16395, 0))
                _count_16408 = glam_release!(_count_16408, glam_args)
                while _condition_16413[]
                    _condition_16413 = glam_release!(_condition_16413, glam_args)
                    _D_bucket_prev_16396 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16395, 0), ))
                    _D_reached_16411 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16395, 0), ))
                    _count_16408 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_16441 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _D_bucket_prev_16396, _D_bucket_16395 = _D_bucket_16395, _D_bucket_prev_16396
                    (_D_bucket_16395, _D_bucket_prev_16396, _active_16429, _bucket_16406, _condition_16413, _delta_16393, _hi_16410, _init_arg_16441, _lo_16409, _start_16394, D, G, ) = kernel_793b684941bf44799825c851be29efd2(_D_bucket_16395, G, D, _lo_16409, _hi_16410, _active_16429, _bucket_16406, _delta_16393, _start_16394, _D_bucket_prev_16396, _D_reached_16411, _count_16408, _condition_16413, _init_arg_16441, finch_size(_D_bucket_16395, 0), finch_size(G, 1), finch_size(D, 0), finch_size(_D_bucket_prev_16396, 0), finch_size(_D_reached_16411, 0))
                    _D_reached_16411 = glam_release!(_D_reached_16411, glam_args)
                    _count_16408 = glam_release!(_count_16408, glam_args)
                    __active_16429_alt_16440 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16441[]))), Int(_init_arg_16441[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16441[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_16441 = glam_release!(_init_arg_16441, glam_args)
                    __active_16429_in_dense_16442 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16429_alt_16440, __active_16429_in_dense_16442, _D_bucket_16395, _D_bucket_prev_16396, _active_16429, _bucket_16406, _condition_16413, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, ) = kernel_1903329933b242fa95ff7f900d30a7c3(__active_16429_alt_16440, _D_bucket_16395, _D_bucket_prev_16396, _active_16429, _bucket_16406, _condition_16413, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, __active_16429_in_dense_16442)
                    while _condition_16413[]
                        _condition_16413 = glam_release!(_condition_16413, glam_args)
                        _active_16429 = glam_release!(_active_16429, glam_args)
                        _active_16429 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16396, 0), ))
                        _D_reached_16411 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16396, 0), ))
                        _count_16408 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_16429_alt_16440, __active_16429_in_dense_16442, _D_bucket_16395, _D_bucket_prev_16396, _active_16429, _bucket_16406, _condition_16413, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, ) = kernel_726aa154c3c74a96ab2abadfa8a104a6(_D_bucket_prev_16396, _D_bucket_16395, G, D, _lo_16409, _hi_16410, __active_16429_alt_16440, __active_16429_in_dense_16442, _bucket_16406, _delta_16393, _start_16394, _active_16429, _D_reached_16411, _count_16408, _condition_16413, finch_size(_D_bucket_prev_16396, 0), finch_size(_D_bucket_16395, 0), finch_size(G, 1), finch_size(D, 0), finch_size(_active_16429, 0), finch_size(_D_reached_16411, 0))
                        _D_reached_16411 = glam_release!(_D_reached_16411, glam_args)
                        _count_16408 = glam_release!(_count_16408, glam_args)
                        while _condition_16413[]
                            _condition_16413 = glam_release!(_condition_16413, glam_args)
                            if __active_16429_in_dense_16442[]
                                __active_16429_in_dense_16442 = glam_release!(__active_16429_in_dense_16442, glam_args)
                                _active_16429 = glam_release!(_active_16429, glam_args)
                                _active_16429 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16396, 0), ))
                                __active_16429_nnz_16445 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                __active_16429_use_dense_16443 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_16429_to_sparse_16444 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16429_alt_16440, __active_16429_to_sparse_16444, __active_16429_use_dense_16443, _D_bucket_16395, _D_bucket_prev_16396, _active_16429, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, ) = kernel_7b8e54463550451e921ee75ba679986e(_D_bucket_prev_16396, _D_bucket_16395, __active_16429_alt_16440, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, _active_16429, __active_16429_nnz_16445, __active_16429_use_dense_16443, __active_16429_to_sparse_16444, finch_size(_D_bucket_prev_16396, 0), finch_size(_active_16429, 0))
                                __active_16429_nnz_16445 = glam_release!(__active_16429_nnz_16445, glam_args)
                                if __active_16429_to_sparse_16444[]
                                    __active_16429_to_sparse_16444 = glam_release!(__active_16429_to_sparse_16444, glam_args)
                                    __active_16429_alt_16440 = glam_release!(__active_16429_alt_16440, glam_args)
                                    __active_16429_alt_16440 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16429, 0), ))
                                    (__active_16429_alt_16440, __active_16429_use_dense_16443, _D_bucket_16395, _D_bucket_prev_16396, _active_16429, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, ) = kernel_df5211577b2d48d5a85651f552e08736(_active_16429, __active_16429_use_dense_16443, _D_bucket_16395, _D_bucket_prev_16396, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, __active_16429_alt_16440, finch_size(_active_16429, 0))
                                else
                                    __active_16429_to_sparse_16444 = glam_release!(__active_16429_to_sparse_16444, glam_args)
                                end
                            else
                                __active_16429_in_dense_16442 = glam_release!(__active_16429_in_dense_16442, glam_args)
                                __active_16429_alt_16440 = glam_release!(__active_16429_alt_16440, glam_args)
                                __active_16429_alt_16440 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16396, 0), ))
                                (__active_16429_alt_16440, _D_bucket_16395, _D_bucket_prev_16396, _active_16429, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, ) = kernel_fcce09161e574c979986d0e9d9d6c595(_D_bucket_prev_16396, _D_bucket_16395, _active_16429, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, __active_16429_alt_16440, finch_size(_D_bucket_prev_16396, 0))
                                __active_16429_stored_16446 = glam_dimension_size(__active_16429_alt_16440, 0)
                                __active_16429_use_dense_16443 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16429_alt_16440, __active_16429_use_dense_16443, _D_bucket_16395, _D_bucket_prev_16396, _active_16429, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, ) = kernel_12508a025a9f404c83ebc6ef60927f58(__active_16429_stored_16446, __active_16429_alt_16440, _D_bucket_16395, _D_bucket_prev_16396, _active_16429, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, __active_16429_use_dense_16443)
                                __active_16429_stored_16446 = glam_release!(__active_16429_stored_16446, glam_args)
                                if __active_16429_use_dense_16443[]
                                    _active_16429 = glam_release!(_active_16429, glam_args)
                                    _active_16429 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16429_alt_16440, 0), ))
                                    (__active_16429_alt_16440, __active_16429_use_dense_16443, _D_bucket_16395, _D_bucket_prev_16396, _active_16429, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, ) = kernel_3c550347d09c4cd395ac35f88308301c(__active_16429_alt_16440, __active_16429_use_dense_16443, _D_bucket_16395, _D_bucket_prev_16396, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, _active_16429, finch_size(__active_16429_alt_16440, 0))
                                end
                            end
                            __active_16429_in_dense_16442 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16429_alt_16440, __active_16429_in_dense_16442, __active_16429_use_dense_16443, _D_bucket_16395, _D_bucket_prev_16396, _active_16429, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, ) = kernel_f9fb3052cb934b5f98c16e2380c42671(__active_16429_use_dense_16443, __active_16429_alt_16440, _D_bucket_16395, _D_bucket_prev_16396, _active_16429, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, __active_16429_in_dense_16442)
                            if __active_16429_use_dense_16443[]
                                __active_16429_use_dense_16443 = glam_release!(__active_16429_use_dense_16443, glam_args)
                                _D_reached_16411 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                (__active_16429_alt_16440, __active_16429_in_dense_16442, _D_bucket_prev_16396, _D_reached_16411, _active_16429, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, ) = kernel_bd41b7e164c04e26b49615b0b9b950d4(_active_16429, _D_bucket_16395, _D_bucket_prev_16396, G, __active_16429_alt_16440, __active_16429_in_dense_16442, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, _D_reached_16411, finch_size(_active_16429, 0), finch_size(G, 1))
                                _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                            else
                                __active_16429_use_dense_16443 = glam_release!(__active_16429_use_dense_16443, glam_args)
                                _D_reached_16411 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                (__active_16429_alt_16440, __active_16429_in_dense_16442, _D_bucket_prev_16396, _D_reached_16411, _active_16429, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, ) = kernel_bd3aa59106af4442a3e1775f109203da(__active_16429_alt_16440, _D_bucket_16395, _D_bucket_prev_16396, G, __active_16429_in_dense_16442, _active_16429, _bucket_16406, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, _D_reached_16411, finch_size(__active_16429_alt_16440, 0), finch_size(G, 1))
                                _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                            end
                            _D_bucket_16395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_16408 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16429_alt_16440, __active_16429_in_dense_16442, _D_bucket_16395, _D_bucket_prev_16396, _active_16429, _bucket_16406, _condition_16413, _delta_16393, _hi_16410, _lo_16409, _start_16394, D, G, ) = kernel_410205297e864a0f85a286a12cee3658(D, _D_reached_16411, _lo_16409, _hi_16410, _D_bucket_prev_16396, __active_16429_alt_16440, __active_16429_in_dense_16442, _active_16429, _bucket_16406, _delta_16393, _start_16394, G, _D_bucket_16395, _count_16408, _condition_16413, finch_size(D, 0), finch_size(_D_reached_16411, 0), finch_size(_D_bucket_16395, 0))
                            _D_reached_16411 = glam_release!(_D_reached_16411, glam_args)
                            _count_16408 = glam_release!(_count_16408, glam_args)
                        end
                        _condition_16413 = glam_release!(_condition_16413, glam_args)
                        break
                    end
                    _condition_16413 = glam_release!(_condition_16413, glam_args)
                    __active_16429_in_alt_16447 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16429_alt_16440, __active_16429_in_alt_16447, _active_16429, _bucket_16406, _delta_16393, _start_16394, D, G, ) = kernel_b2f38c0eb71c4482954096b477096c1d(__active_16429_in_dense_16442, __active_16429_alt_16440, _active_16429, _bucket_16406, _delta_16393, _start_16394, D, G, __active_16429_in_alt_16447)
                    __active_16429_in_dense_16442 = glam_release!(__active_16429_in_dense_16442, glam_args)
                    _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                    _D_bucket_prev_16396 = glam_release!(_D_bucket_prev_16396, glam_args)
                    _hi_16410 = glam_release!(_hi_16410, glam_args)
                    _lo_16409 = glam_release!(_lo_16409, glam_args)
                    if __active_16429_in_alt_16447[]
                        __active_16429_in_alt_16447 = glam_release!(__active_16429_in_alt_16447, glam_args)
                        _active_16429 = glam_release!(_active_16429, glam_args)
                        _active_16429 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16429_alt_16440, 0), ))
                        (_active_16429, _bucket_16406, _delta_16393, _start_16394, D, G, ) = kernel_3dafb5d14b7a4858ba39fd12f711972e(__active_16429_alt_16440, _bucket_16406, _delta_16393, _start_16394, D, G, _active_16429, finch_size(__active_16429_alt_16440, 0))
                        __active_16429_alt_16440 = glam_release!(__active_16429_alt_16440, glam_args)
                    else
                        __active_16429_in_alt_16447 = glam_release!(__active_16429_in_alt_16447, glam_args)
                        __active_16429_alt_16440 = glam_release!(__active_16429_alt_16440, glam_args)
                    end
                    break
                end
                _condition_16413 = glam_release!(_condition_16413, glam_args)
                _remaining_16407 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16414 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_active_16429, _bucket_16406, _condition_16414, _delta_16393, _start_16394, D, G, ) = kernel_df1bda7677834c498b12d4d8c7b01683(_bucket_16406, D, _start_16394, _delta_16393, _active_16429, G, _remaining_16407, _condition_16414, finch_size(D, 0))
                _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                _hi_16410 = glam_release!(_hi_16410, glam_args)
                _lo_16409 = glam_release!(_lo_16409, glam_args)
                _remaining_16407 = glam_release!(_remaining_16407, glam_args)
            end
            _condition_16414 = glam_release!(_condition_16414, glam_args)
            _active_16429 = glam_release!(_active_16429, glam_args)
            _bucket_16406 = glam_release!(_bucket_16406, glam_args)
            _delta_16393 = glam_release!(_delta_16393, glam_args)
            _start_16394 = glam_release!(_start_16394, glam_args)
        else
            _condition_16426 = glam_release!(_condition_16426, glam_args)
            _G_L_16399 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_16402 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_16415 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_16416 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_16425 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_16402, _G_L_16399, _bucket_16415, _condition_16425, _delta_16393, _start_16394, D, ) = kernel_c337b6927e4a48899774764b70f21030(_delta_16393, G, _start_16394, D, _G_L_16399, _G_H_16402, _bucket_16415, _remaining_16416, _condition_16425, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
            _remaining_16416 = glam_release!(_remaining_16416, glam_args)
            while _condition_16425[]
                _condition_16425 = glam_release!(_condition_16425, glam_args)
                _lo_16418 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16419 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_16417 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16424 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_16395, _G_H_16402, _G_L_16399, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_ab1f18b2bd1b4398a012c0a7c0922313(_start_16394, _bucket_16415, _delta_16393, D, _G_H_16402, _G_L_16399, _lo_16418, _hi_16419, _D_bucket_16395, _count_16417, _condition_16424, finch_size(D, 0), finch_size(_D_bucket_16395, 0))
                _count_16417 = glam_release!(_count_16417, glam_args)
                while _condition_16424[]
                    _condition_16424 = glam_release!(_condition_16424, glam_args)
                    _D_bucket_prev_16396 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16395, 0), ))
                    _init_arg_16437 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _bucket_16415, _delta_16393, _hi_16419, _init_arg_16437, _lo_16418, _start_16394, D, ) = kernel_769ec34306884496af384198cec58100(_D_bucket_16395, _G_H_16402, _G_L_16399, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _D_bucket_prev_16396, _init_arg_16437, finch_size(_D_bucket_16395, 0))
                    _active_16430 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16437[]))), Int(_init_arg_16437[])))
                    _init_arg_16437 = glam_release!(_init_arg_16437, glam_args)
                    _D_reached_16420 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16395, 0), ))
                    _count_16417 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16424 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_16449 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _init_arg_16449, _lo_16418, _start_16394, D, ) = kernel_57f6c3fdf4f5440b984783a70be85cc0(_D_bucket_16395, _G_L_16399, D, _lo_16418, _hi_16419, _D_bucket_prev_16396, _active_16430, _G_H_16402, _bucket_16415, _delta_16393, _start_16394, _D_reached_16420, _count_16417, _condition_16424, _init_arg_16449, finch_size(_D_bucket_16395, 0), finch_size(_G_L_16399, 1), finch_size(D, 0), finch_size(_D_reached_16420, 0))
                    _D_reached_16420 = glam_release!(_D_reached_16420, glam_args)
                    _active_16430 = glam_release!(_active_16430, glam_args)
                    _count_16417 = glam_release!(_count_16417, glam_args)
                    __active_16430_alt_16448 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16449[]))), Int(_init_arg_16449[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16449[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_16449 = glam_release!(_init_arg_16449, glam_args)
                    __active_16430_in_dense_16450 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16430_alt_16448, __active_16430_in_dense_16450, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_ad6969082bff401390620fb58a64bcb2(__active_16430_alt_16448, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_in_dense_16450)
                    while _condition_16424[]
                        _condition_16424 = glam_release!(_condition_16424, glam_args)
                        _active_16430 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16396, 0), ))
                        _D_reached_16420 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16396, 0), ))
                        _count_16417 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16424 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_16430_alt_16448, __active_16430_in_dense_16450, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_289103171f694176b90f4f8196fa89f4(_D_bucket_prev_16396, _D_bucket_16395, _G_L_16399, D, _lo_16418, _hi_16419, __active_16430_alt_16448, __active_16430_in_dense_16450, _G_H_16402, _bucket_16415, _delta_16393, _start_16394, _active_16430, _D_reached_16420, _count_16417, _condition_16424, finch_size(_D_bucket_prev_16396, 0), finch_size(_D_bucket_16395, 0), finch_size(_G_L_16399, 1), finch_size(D, 0), finch_size(_active_16430, 0), finch_size(_D_reached_16420, 0))
                        _D_reached_16420 = glam_release!(_D_reached_16420, glam_args)
                        _count_16417 = glam_release!(_count_16417, glam_args)
                        while _condition_16424[]
                            _condition_16424 = glam_release!(_condition_16424, glam_args)
                            if __active_16430_in_dense_16450[]
                                __active_16430_in_dense_16450 = glam_release!(__active_16430_in_dense_16450, glam_args)
                                _active_16430 = glam_release!(_active_16430, glam_args)
                                _active_16430 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16396, 0), ))
                                __active_16430_nnz_16453 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                __active_16430_use_dense_16451 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_16430_to_sparse_16452 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16430_alt_16448, __active_16430_to_sparse_16452, __active_16430_use_dense_16451, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_56c45315a5224498b1ce041bf03443ca(_D_bucket_prev_16396, _D_bucket_16395, __active_16430_alt_16448, _G_H_16402, _G_L_16399, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _active_16430, __active_16430_nnz_16453, __active_16430_use_dense_16451, __active_16430_to_sparse_16452, finch_size(_D_bucket_prev_16396, 0), finch_size(_active_16430, 0))
                                __active_16430_nnz_16453 = glam_release!(__active_16430_nnz_16453, glam_args)
                                if __active_16430_to_sparse_16452[]
                                    __active_16430_to_sparse_16452 = glam_release!(__active_16430_to_sparse_16452, glam_args)
                                    __active_16430_alt_16448 = glam_release!(__active_16430_alt_16448, glam_args)
                                    __active_16430_alt_16448 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16430, 0), ))
                                    (__active_16430_alt_16448, __active_16430_use_dense_16451, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_61f051a6053b4d38892f5ead79fbda9d(_active_16430, __active_16430_use_dense_16451, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_alt_16448, finch_size(_active_16430, 0))
                                else
                                    __active_16430_to_sparse_16452 = glam_release!(__active_16430_to_sparse_16452, glam_args)
                                end
                            else
                                __active_16430_in_dense_16450 = glam_release!(__active_16430_in_dense_16450, glam_args)
                                __active_16430_alt_16448 = glam_release!(__active_16430_alt_16448, glam_args)
                                __active_16430_alt_16448 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16396, 0), ))
                                (__active_16430_alt_16448, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_a2098a2d7fdc49f3abb74d2b4db3c8d3(_D_bucket_prev_16396, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_alt_16448, finch_size(_D_bucket_prev_16396, 0))
                                __active_16430_stored_16454 = glam_dimension_size(__active_16430_alt_16448, 0)
                                __active_16430_use_dense_16451 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16430_alt_16448, __active_16430_use_dense_16451, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_f8224986fd2f4371ba700f3e983356f5(__active_16430_stored_16454, __active_16430_alt_16448, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_use_dense_16451)
                                __active_16430_stored_16454 = glam_release!(__active_16430_stored_16454, glam_args)
                                if __active_16430_use_dense_16451[]
                                    _active_16430 = glam_release!(_active_16430, glam_args)
                                    _active_16430 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16430_alt_16448, 0), ))
                                    (__active_16430_alt_16448, __active_16430_use_dense_16451, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_214a6a05588245c9bcea74612acef9ef(__active_16430_alt_16448, __active_16430_use_dense_16451, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _active_16430, finch_size(__active_16430_alt_16448, 0))
                                end
                            end
                            __active_16430_in_dense_16450 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16430_alt_16448, __active_16430_in_dense_16450, __active_16430_use_dense_16451, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_78326a011b654eee99829b6d061ed9bf(__active_16430_use_dense_16451, __active_16430_alt_16448, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_in_dense_16450)
                            if __active_16430_use_dense_16451[]
                                __active_16430_use_dense_16451 = glam_release!(__active_16430_use_dense_16451, glam_args)
                                _D_reached_16420 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16399, 1), ))
                                (__active_16430_alt_16448, __active_16430_in_dense_16450, _D_bucket_prev_16396, _D_reached_16420, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_41e333e73a6748ab9ab72b2f5de987ff(_active_16430, _D_bucket_16395, _D_bucket_prev_16396, _G_L_16399, __active_16430_alt_16448, __active_16430_in_dense_16450, _G_H_16402, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _D_reached_16420, finch_size(_active_16430, 0), finch_size(_G_L_16399, 1))
                                _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                            else
                                __active_16430_use_dense_16451 = glam_release!(__active_16430_use_dense_16451, glam_args)
                                _D_reached_16420 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16399, 1), ))
                                (__active_16430_alt_16448, __active_16430_in_dense_16450, _D_bucket_prev_16396, _D_reached_16420, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_840b2b12c0b643849074c6f58c9da7ad(__active_16430_alt_16448, _D_bucket_16395, _D_bucket_prev_16396, _G_L_16399, __active_16430_in_dense_16450, _G_H_16402, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _D_reached_16420, finch_size(__active_16430_alt_16448, 0), finch_size(_G_L_16399, 1))
                                _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                            end
                            _D_bucket_16395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_16417 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16424 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16430_alt_16448, __active_16430_in_dense_16450, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_7e1896a01d454c90bcdd3c83cefb32cb(D, _D_reached_16420, _lo_16418, _hi_16419, _D_bucket_prev_16396, __active_16430_alt_16448, __active_16430_in_dense_16450, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _start_16394, _D_bucket_16395, _count_16417, _condition_16424, finch_size(D, 0), finch_size(_D_reached_16420, 0), finch_size(_D_bucket_16395, 0))
                            _D_reached_16420 = glam_release!(_D_reached_16420, glam_args)
                            _count_16417 = glam_release!(_count_16417, glam_args)
                        end
                        _condition_16424 = glam_release!(_condition_16424, glam_args)
                        break
                    end
                    _condition_16424 = glam_release!(_condition_16424, glam_args)
                    __active_16430_in_alt_16455 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16430_in_alt_16455, _G_H_16402, _G_L_16399, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_292c50f37ab244fb99a37d3910685334(__active_16430_in_dense_16450, _G_H_16402, _G_L_16399, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_in_alt_16455)
                    __active_16430_alt_16448 = glam_release!(__active_16430_alt_16448, glam_args)
                    __active_16430_in_dense_16450 = glam_release!(__active_16430_in_dense_16450, glam_args)
                    _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                    _D_bucket_prev_16396 = glam_release!(_D_bucket_prev_16396, glam_args)
                    _active_16430 = glam_release!(_active_16430, glam_args)
                    if __active_16430_in_alt_16455[]
                        __active_16430_in_alt_16455 = glam_release!(__active_16430_in_alt_16455, glam_args)
                    else
                        __active_16430_in_alt_16455 = glam_release!(__active_16430_in_alt_16455, glam_args)
                    end
                    break
                end
                _condition_16424 = glam_release!(_condition_16424, glam_args)
                _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                _D_bucket_16395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_16395_prev_16431 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _init_arg_16438 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_16395_prev_16431, _D_bucket_16395, _G_H_16402, _G_L_16399, _bucket_16415, _delta_16393, _init_arg_16438, _start_16394, D, ) = kernel_6a8b358e350e4564b03c3bec3fa17b0b(D, _lo_16418, _hi_16419, _G_H_16402, _G_L_16399, _bucket_16415, _delta_16393, _start_16394, _D_bucket_16395, __D_bucket_16395_prev_16431, _init_arg_16438, finch_size(D, 0), finch_size(_D_bucket_16395, 0))
                _hi_16419 = glam_release!(_hi_16419, glam_args)
                _lo_16418 = glam_release!(_lo_16418, glam_args)
                _active_16432 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16438[]))), Int(_init_arg_16438[])))
                _init_arg_16438 = glam_release!(_init_arg_16438, glam_args)
                _D_reached_heavy_16422 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_16402, 1), ))
                _remaining_16416 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16425 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_16436 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_16395_prev_16431, _G_H_16402, _G_L_16399, _active_16432, _bucket_16415, _condition_16425, _delta_16393, _init_arg_16436, _start_16394, D, ) = kernel_b130bbc665d2497fb544237e9aaec34f(_D_bucket_16395, _G_H_16402, D, _bucket_16415, _start_16394, _delta_16393, __D_bucket_16395_prev_16431, _G_L_16399, _active_16432, _D_reached_heavy_16422, _remaining_16416, _condition_16425, _init_arg_16436, finch_size(_D_bucket_16395, 0), finch_size(_G_H_16402, 1), finch_size(D, 0), finch_size(_D_reached_heavy_16422, 0))
                _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                _D_reached_heavy_16422 = glam_release!(_D_reached_heavy_16422, glam_args)
                _remaining_16416 = glam_release!(_remaining_16416, glam_args)
                _active_16430 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16436[]))), Int(_init_arg_16436[])))
                _init_arg_16436 = glam_release!(_init_arg_16436, glam_args)
                _init_arg_16465 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_16395_prev_16431, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _condition_16425, _delta_16393, _init_arg_16465, _start_16394, D, ) = kernel_687038c7b81540fda74c505ecf137938(_active_16432, __D_bucket_16395_prev_16431, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _condition_16425, _delta_16393, _start_16394, D, _init_arg_16465)
                _active_16432 = glam_release!(_active_16432, glam_args)
                __active_16432_alt_16464 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16465[]))), Int(_init_arg_16465[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16465[])), Finch.PlusOneVector(Int64[])))
                _init_arg_16465 = glam_release!(_init_arg_16465, glam_args)
                __active_16432_in_dense_16466 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _condition_16425, _delta_16393, _start_16394, D, ) = kernel_eb13b676fd4a462a9798368f759f6238(__D_bucket_16395_prev_16431, __active_16432_alt_16464, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _condition_16425, _delta_16393, _start_16394, D, __active_16432_in_dense_16466)
                while _condition_16425[]
                    _condition_16425 = glam_release!(_condition_16425, glam_args)
                    _lo_16418 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_16419 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_16395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_16417 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16424 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_be7cacd876494273bca49028ad0ed0e1(_start_16394, _bucket_16415, _delta_16393, D, __D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _lo_16418, _hi_16419, _D_bucket_16395, _count_16417, _condition_16424, finch_size(D, 0), finch_size(_D_bucket_16395, 0))
                    _count_16417 = glam_release!(_count_16417, glam_args)
                    while _condition_16424[]
                        _condition_16424 = glam_release!(_condition_16424, glam_args)
                        _D_bucket_prev_16396 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16395, 0), ))
                        _D_reached_16420 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16395, 0), ))
                        _count_16417 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16424 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_16457 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _D_bucket_prev_16396, _D_bucket_16395 = _D_bucket_16395, _D_bucket_prev_16396
                        (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _init_arg_16457, _lo_16418, _start_16394, D, ) = kernel_a70eed6fa86546e58793a678b6345b9b(_D_bucket_16395, _G_L_16399, D, _lo_16418, _hi_16419, _active_16430, __D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _bucket_16415, _delta_16393, _start_16394, _D_bucket_prev_16396, _D_reached_16420, _count_16417, _condition_16424, _init_arg_16457, finch_size(_D_bucket_16395, 0), finch_size(_G_L_16399, 1), finch_size(D, 0), finch_size(_D_bucket_prev_16396, 0), finch_size(_D_reached_16420, 0))
                        _D_reached_16420 = glam_release!(_D_reached_16420, glam_args)
                        _count_16417 = glam_release!(_count_16417, glam_args)
                        __active_16430_alt_16456 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16457[]))), Int(_init_arg_16457[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16457[])), Finch.PlusOneVector(Int64[])))
                        _init_arg_16457 = glam_release!(_init_arg_16457, glam_args)
                        __active_16430_in_dense_16458 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_c642cf86b60d4759aee4cba2dcaf2bc6(__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_in_dense_16458)
                        while _condition_16424[]
                            _condition_16424 = glam_release!(_condition_16424, glam_args)
                            _active_16430 = glam_release!(_active_16430, glam_args)
                            _active_16430 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16396, 0), ))
                            _D_reached_16420 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16396, 0), ))
                            _count_16417 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16424 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_29be3a24d5274a5e9b456e731ec63918(_D_bucket_prev_16396, _D_bucket_16395, _G_L_16399, D, _lo_16418, _hi_16419, __D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _bucket_16415, _delta_16393, _start_16394, _active_16430, _D_reached_16420, _count_16417, _condition_16424, finch_size(_D_bucket_prev_16396, 0), finch_size(_D_bucket_16395, 0), finch_size(_G_L_16399, 1), finch_size(D, 0), finch_size(_active_16430, 0), finch_size(_D_reached_16420, 0))
                            _D_reached_16420 = glam_release!(_D_reached_16420, glam_args)
                            _count_16417 = glam_release!(_count_16417, glam_args)
                            while _condition_16424[]
                                _condition_16424 = glam_release!(_condition_16424, glam_args)
                                if __active_16430_in_dense_16458[]
                                    __active_16430_in_dense_16458 = glam_release!(__active_16430_in_dense_16458, glam_args)
                                    _active_16430 = glam_release!(_active_16430, glam_args)
                                    _active_16430 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16396, 0), ))
                                    __active_16430_nnz_16461 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    __active_16430_use_dense_16459 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_16430_to_sparse_16460 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_to_sparse_16460, __active_16430_use_dense_16459, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_0c65141bd5b144feab68e84eb170eaa8(_D_bucket_prev_16396, _D_bucket_16395, __D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _active_16430, __active_16430_nnz_16461, __active_16430_use_dense_16459, __active_16430_to_sparse_16460, finch_size(_D_bucket_prev_16396, 0), finch_size(_active_16430, 0))
                                    __active_16430_nnz_16461 = glam_release!(__active_16430_nnz_16461, glam_args)
                                    if __active_16430_to_sparse_16460[]
                                        __active_16430_to_sparse_16460 = glam_release!(__active_16430_to_sparse_16460, glam_args)
                                        __active_16430_alt_16456 = glam_release!(__active_16430_alt_16456, glam_args)
                                        __active_16430_alt_16456 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16430, 0), ))
                                        (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_use_dense_16459, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_1e7ff92086c34d5289936f0d19714ee4(_active_16430, __D_bucket_16395_prev_16431, __active_16430_use_dense_16459, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_alt_16456, finch_size(_active_16430, 0))
                                    else
                                        __active_16430_to_sparse_16460 = glam_release!(__active_16430_to_sparse_16460, glam_args)
                                    end
                                else
                                    __active_16430_in_dense_16458 = glam_release!(__active_16430_in_dense_16458, glam_args)
                                    __active_16430_alt_16456 = glam_release!(__active_16430_alt_16456, glam_args)
                                    __active_16430_alt_16456 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16396, 0), ))
                                    (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_1294963fdc98496e862e5cb0420d2a83(_D_bucket_prev_16396, _D_bucket_16395, __D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_alt_16456, finch_size(_D_bucket_prev_16396, 0))
                                    __active_16430_stored_16462 = glam_dimension_size(__active_16430_alt_16456, 0)
                                    __active_16430_use_dense_16459 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_use_dense_16459, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_a225fd28187d4bcc95214c4114fdf226(__active_16430_stored_16462, __active_16430_alt_16456, __D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_use_dense_16459)
                                    __active_16430_stored_16462 = glam_release!(__active_16430_stored_16462, glam_args)
                                    if __active_16430_use_dense_16459[]
                                        _active_16430 = glam_release!(_active_16430, glam_args)
                                        _active_16430 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16430_alt_16456, 0), ))
                                        (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_use_dense_16459, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_fcf8a3add9544092bb59ace0beab1b0a(__active_16430_alt_16456, __D_bucket_16395_prev_16431, __active_16430_use_dense_16459, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _active_16430, finch_size(__active_16430_alt_16456, 0))
                                    end
                                end
                                __active_16430_in_dense_16458 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16430_use_dense_16459, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_edad81e95aab4aae8e4315a1f78cc9a3(__active_16430_use_dense_16459, __D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_in_dense_16458)
                                if __active_16430_use_dense_16459[]
                                    __active_16430_use_dense_16459 = glam_release!(__active_16430_use_dense_16459, glam_args)
                                    _D_reached_16420 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16399, 1), ))
                                    (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_prev_16396, _D_reached_16420, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_44f6f57d4c2f415aa738fa0ff4f0fc88(_active_16430, _D_bucket_16395, _D_bucket_prev_16396, _G_L_16399, __D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _D_reached_16420, finch_size(_active_16430, 0), finch_size(_G_L_16399, 1))
                                    _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                                else
                                    __active_16430_use_dense_16459 = glam_release!(__active_16430_use_dense_16459, glam_args)
                                    _D_reached_16420 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16399, 1), ))
                                    (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_prev_16396, _D_reached_16420, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_5800d1d9da5a4c8da3aa8db0af781661(__active_16430_alt_16456, _D_bucket_16395, _D_bucket_prev_16396, _G_L_16399, __D_bucket_16395_prev_16431, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _D_reached_16420, finch_size(__active_16430_alt_16456, 0), finch_size(_G_L_16399, 1))
                                    _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                                end
                                _D_bucket_16395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                _count_16417 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_16424 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_f99944d97a764e3fb39372771f38370a(D, _D_reached_16420, _lo_16418, _hi_16419, _D_bucket_prev_16396, __D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _start_16394, _D_bucket_16395, _count_16417, _condition_16424, finch_size(D, 0), finch_size(_D_reached_16420, 0), finch_size(_D_bucket_16395, 0))
                                _D_reached_16420 = glam_release!(_D_reached_16420, glam_args)
                                _count_16417 = glam_release!(_count_16417, glam_args)
                            end
                            _condition_16424 = glam_release!(_condition_16424, glam_args)
                            break
                        end
                        _condition_16424 = glam_release!(_condition_16424, glam_args)
                        __active_16430_in_alt_16463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_alt_16463, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_c835651264644f3799059afbbacb7a82(__active_16430_in_dense_16458, __D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_in_alt_16463)
                        __active_16430_in_dense_16458 = glam_release!(__active_16430_in_dense_16458, glam_args)
                        _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                        _D_bucket_prev_16396 = glam_release!(_D_bucket_prev_16396, glam_args)
                        if __active_16430_in_alt_16463[]
                            __active_16430_in_alt_16463 = glam_release!(__active_16430_in_alt_16463, glam_args)
                            _active_16430 = glam_release!(_active_16430, glam_args)
                            _active_16430 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16430_alt_16456, 0), ))
                            (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_44bdfc72460344b0b406213d0d8f8253(__active_16430_alt_16456, __D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _active_16430, finch_size(__active_16430_alt_16456, 0))
                            __active_16430_alt_16456 = glam_release!(__active_16430_alt_16456, glam_args)
                        else
                            __active_16430_in_alt_16463 = glam_release!(__active_16430_in_alt_16463, glam_args)
                            __active_16430_alt_16456 = glam_release!(__active_16430_alt_16456, glam_args)
                        end
                        break
                    end
                    _condition_16424 = glam_release!(_condition_16424, glam_args)
                    _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                    _D_bucket_16395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _active_16432 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_heavy_16422 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _remaining_16416 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16425 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _condition_16425, _delta_16393, _start_16394, D, ) = kernel_736392b7bea34b16a887dcf5185c60db(D, _lo_16418, _hi_16419, __D_bucket_16395_prev_16431, _G_H_16402, _bucket_16415, _start_16394, _delta_16393, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_L_16399, _active_16430, _D_bucket_16395, _active_16432, _D_reached_heavy_16422, _remaining_16416, _condition_16425, finch_size(D, 0), finch_size(__D_bucket_16395_prev_16431, 0), finch_size(_G_H_16402, 1), finch_size(_active_16432, 0), finch_size(_D_reached_heavy_16422, 0))
                    _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                    _D_reached_heavy_16422 = glam_release!(_D_reached_heavy_16422, glam_args)
                    _hi_16419 = glam_release!(_hi_16419, glam_args)
                    _lo_16418 = glam_release!(_lo_16418, glam_args)
                    _remaining_16416 = glam_release!(_remaining_16416, glam_args)
                    while _condition_16425[]
                        _condition_16425 = glam_release!(_condition_16425, glam_args)
                        _lo_16418 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_16419 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_16395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _count_16417 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16424 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_3a40d7c6ad2e4b8c909d5c9724aa7b60(_start_16394, _bucket_16415, _delta_16393, D, __D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _lo_16418, _hi_16419, _D_bucket_16395, _count_16417, _condition_16424, finch_size(D, 0), finch_size(_D_bucket_16395, 0))
                        _count_16417 = glam_release!(_count_16417, glam_args)
                        while _condition_16424[]
                            _condition_16424 = glam_release!(_condition_16424, glam_args)
                            _D_bucket_prev_16396 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16395, 0), ))
                            _D_reached_16420 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16395, 0), ))
                            _count_16417 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16424 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_16457 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _D_bucket_prev_16396, _D_bucket_16395 = _D_bucket_16395, _D_bucket_prev_16396
                            (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _init_arg_16457, _lo_16418, _start_16394, D, ) = kernel_009862e852d34632b360b038d58ca0b0(_D_bucket_16395, _G_L_16399, D, _lo_16418, _hi_16419, _active_16430, __D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _active_16432, _bucket_16415, _delta_16393, _start_16394, _D_bucket_prev_16396, _D_reached_16420, _count_16417, _condition_16424, _init_arg_16457, finch_size(_D_bucket_16395, 0), finch_size(_G_L_16399, 1), finch_size(D, 0), finch_size(_D_bucket_prev_16396, 0), finch_size(_D_reached_16420, 0))
                            _D_reached_16420 = glam_release!(_D_reached_16420, glam_args)
                            _count_16417 = glam_release!(_count_16417, glam_args)
                            __active_16430_alt_16456 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16457[]))), Int(_init_arg_16457[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16457[])), Finch.PlusOneVector(Int64[])))
                            _init_arg_16457 = glam_release!(_init_arg_16457, glam_args)
                            __active_16430_in_dense_16458 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_bca3f6e106534bdf8189ab6787a1757e(__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_in_dense_16458)
                            while _condition_16424[]
                                _condition_16424 = glam_release!(_condition_16424, glam_args)
                                _active_16430 = glam_release!(_active_16430, glam_args)
                                _active_16430 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16396, 0), ))
                                _D_reached_16420 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16396, 0), ))
                                _count_16417 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_16424 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_4a38625507294023af5ac405a26ab123(_D_bucket_prev_16396, _D_bucket_16395, _G_L_16399, D, _lo_16418, _hi_16419, __D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _active_16432, _bucket_16415, _delta_16393, _start_16394, _active_16430, _D_reached_16420, _count_16417, _condition_16424, finch_size(_D_bucket_prev_16396, 0), finch_size(_D_bucket_16395, 0), finch_size(_G_L_16399, 1), finch_size(D, 0), finch_size(_active_16430, 0), finch_size(_D_reached_16420, 0))
                                _D_reached_16420 = glam_release!(_D_reached_16420, glam_args)
                                _count_16417 = glam_release!(_count_16417, glam_args)
                                while _condition_16424[]
                                    _condition_16424 = glam_release!(_condition_16424, glam_args)
                                    if __active_16430_in_dense_16458[]
                                        __active_16430_in_dense_16458 = glam_release!(__active_16430_in_dense_16458, glam_args)
                                        _active_16430 = glam_release!(_active_16430, glam_args)
                                        _active_16430 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16396, 0), ))
                                        __active_16430_nnz_16461 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                        __active_16430_use_dense_16459 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_16430_to_sparse_16460 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_to_sparse_16460, __active_16430_use_dense_16459, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_4c4287348db845a69532d3458498e4eb(_D_bucket_prev_16396, _D_bucket_16395, __D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _active_16430, __active_16430_nnz_16461, __active_16430_use_dense_16459, __active_16430_to_sparse_16460, finch_size(_D_bucket_prev_16396, 0), finch_size(_active_16430, 0))
                                        __active_16430_nnz_16461 = glam_release!(__active_16430_nnz_16461, glam_args)
                                        if __active_16430_to_sparse_16460[]
                                            __active_16430_to_sparse_16460 = glam_release!(__active_16430_to_sparse_16460, glam_args)
                                            __active_16430_alt_16456 = glam_release!(__active_16430_alt_16456, glam_args)
                                            __active_16430_alt_16456 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16430, 0), ))
                                            (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_use_dense_16459, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_4ce4336ecd4a4cecbe7c8dd5a3d66485(_active_16430, __D_bucket_16395_prev_16431, __active_16430_use_dense_16459, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_alt_16456, finch_size(_active_16430, 0))
                                        else
                                            __active_16430_to_sparse_16460 = glam_release!(__active_16430_to_sparse_16460, glam_args)
                                        end
                                    else
                                        __active_16430_in_dense_16458 = glam_release!(__active_16430_in_dense_16458, glam_args)
                                        __active_16430_alt_16456 = glam_release!(__active_16430_alt_16456, glam_args)
                                        __active_16430_alt_16456 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16396, 0), ))
                                        (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_972722373ee248d2b7d6653985763874(_D_bucket_prev_16396, _D_bucket_16395, __D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_alt_16456, finch_size(_D_bucket_prev_16396, 0))
                                        __active_16430_stored_16462 = glam_dimension_size(__active_16430_alt_16456, 0)
                                        __active_16430_use_dense_16459 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_use_dense_16459, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_273b24b3c4104fde8bb67899781d06a7(__active_16430_stored_16462, __active_16430_alt_16456, __D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_use_dense_16459)
                                        __active_16430_stored_16462 = glam_release!(__active_16430_stored_16462, glam_args)
                                        if __active_16430_use_dense_16459[]
                                            _active_16430 = glam_release!(_active_16430, glam_args)
                                            _active_16430 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16430_alt_16456, 0), ))
                                            (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_use_dense_16459, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_7b6d148abd634629ba7a6c9d0b099dc4(__active_16430_alt_16456, __D_bucket_16395_prev_16431, __active_16430_use_dense_16459, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _active_16430, finch_size(__active_16430_alt_16456, 0))
                                        end
                                    end
                                    __active_16430_in_dense_16458 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16430_use_dense_16459, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_fdb4ab1bec0746b3830749531312e47c(__active_16430_use_dense_16459, __D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_in_dense_16458)
                                    if __active_16430_use_dense_16459[]
                                        __active_16430_use_dense_16459 = glam_release!(__active_16430_use_dense_16459, glam_args)
                                        _D_reached_16420 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16399, 1), ))
                                        (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_prev_16396, _D_reached_16420, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_c65fd5eff2d74d8f93bdaddb811c3d0d(_active_16430, _D_bucket_16395, _D_bucket_prev_16396, _G_L_16399, __D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _D_reached_16420, finch_size(_active_16430, 0), finch_size(_G_L_16399, 1))
                                        _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                                    else
                                        __active_16430_use_dense_16459 = glam_release!(__active_16430_use_dense_16459, glam_args)
                                        _D_reached_16420 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16399, 1), ))
                                        (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_prev_16396, _D_reached_16420, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_2763a6c6c2914790a56428c254055bd1(__active_16430_alt_16456, _D_bucket_16395, _D_bucket_prev_16396, _G_L_16399, __D_bucket_16395_prev_16431, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _D_reached_16420, finch_size(__active_16430_alt_16456, 0), finch_size(_G_L_16399, 1))
                                        _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                                    end
                                    _D_bucket_16395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                    _count_16417 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    _condition_16424 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _D_bucket_prev_16396, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _condition_16424, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_5fc176cc8c8b4d999c828e5ad87db4a7(D, _D_reached_16420, _lo_16418, _hi_16419, _D_bucket_prev_16396, __D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_dense_16458, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, _D_bucket_16395, _count_16417, _condition_16424, finch_size(D, 0), finch_size(_D_reached_16420, 0), finch_size(_D_bucket_16395, 0))
                                    _D_reached_16420 = glam_release!(_D_reached_16420, glam_args)
                                    _count_16417 = glam_release!(_count_16417, glam_args)
                                end
                                _condition_16424 = glam_release!(_condition_16424, glam_args)
                                break
                            end
                            _condition_16424 = glam_release!(_condition_16424, glam_args)
                            __active_16430_in_alt_16463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16430_in_alt_16463, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_2a52652df5344447896d040666000521(__active_16430_in_dense_16458, __D_bucket_16395_prev_16431, __active_16430_alt_16456, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, __active_16430_in_alt_16463)
                            __active_16430_in_dense_16458 = glam_release!(__active_16430_in_dense_16458, glam_args)
                            _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                            _D_bucket_prev_16396 = glam_release!(_D_bucket_prev_16396, glam_args)
                            if __active_16430_in_alt_16463[]
                                __active_16430_in_alt_16463 = glam_release!(__active_16430_in_alt_16463, glam_args)
                                _active_16430 = glam_release!(_active_16430, glam_args)
                                _active_16430 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16430_alt_16456, 0), ))
                                (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, ) = kernel_3a41be8032124778848615be87edb710(__active_16430_alt_16456, __D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16432, _bucket_16415, _delta_16393, _hi_16419, _lo_16418, _start_16394, D, _active_16430, finch_size(__active_16430_alt_16456, 0))
                                __active_16430_alt_16456 = glam_release!(__active_16430_alt_16456, glam_args)
                            else
                                __active_16430_in_alt_16463 = glam_release!(__active_16430_in_alt_16463, glam_args)
                                __active_16430_alt_16456 = glam_release!(__active_16430_alt_16456, glam_args)
                            end
                            break
                        end
                        _condition_16424 = glam_release!(_condition_16424, glam_args)
                        _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                        _D_bucket_16395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, D, ) = kernel_e0afd3204a774efc99b74c49cf9be65c(D, _lo_16418, _hi_16419, __D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, _D_bucket_16395, finch_size(D, 0))
                        _hi_16419 = glam_release!(_hi_16419, glam_args)
                        _lo_16418 = glam_release!(_lo_16418, glam_args)
                        if __active_16432_in_dense_16466[]
                            __active_16432_in_dense_16466 = glam_release!(__active_16432_in_dense_16466, glam_args)
                            _active_16432 = glam_release!(_active_16432, glam_args)
                            _active_16432 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_16395_prev_16431, 0), ))
                            __active_16432_nnz_16469 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            __active_16432_use_dense_16467 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_16432_to_sparse_16468 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_to_sparse_16468, __active_16432_use_dense_16467, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, D, ) = kernel_fee9327d2fce40aab9a533b030008610(__D_bucket_16395_prev_16431, _D_bucket_16395, __active_16432_alt_16464, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _start_16394, D, _active_16432, __active_16432_nnz_16469, __active_16432_use_dense_16467, __active_16432_to_sparse_16468, finch_size(__D_bucket_16395_prev_16431, 0), finch_size(_active_16432, 0))
                            __active_16432_nnz_16469 = glam_release!(__active_16432_nnz_16469, glam_args)
                            if __active_16432_to_sparse_16468[]
                                __active_16432_to_sparse_16468 = glam_release!(__active_16432_to_sparse_16468, glam_args)
                                __active_16432_alt_16464 = glam_release!(__active_16432_alt_16464, glam_args)
                                __active_16432_alt_16464 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16432, 0), ))
                                (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_use_dense_16467, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, D, ) = kernel_3c4e342100d74beead937d1aca51f50b(_active_16432, __D_bucket_16395_prev_16431, __active_16432_use_dense_16467, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _start_16394, D, __active_16432_alt_16464, finch_size(_active_16432, 0))
                            else
                                __active_16432_to_sparse_16468 = glam_release!(__active_16432_to_sparse_16468, glam_args)
                            end
                        else
                            __active_16432_in_dense_16466 = glam_release!(__active_16432_in_dense_16466, glam_args)
                            __active_16432_alt_16464 = glam_release!(__active_16432_alt_16464, glam_args)
                            __active_16432_alt_16464 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_16395_prev_16431, 0), ))
                            (__D_bucket_16395_prev_16431, __active_16432_alt_16464, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, D, ) = kernel_45a6f55cb4754592850c90dde7d2b095(__D_bucket_16395_prev_16431, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, D, __active_16432_alt_16464, finch_size(__D_bucket_16395_prev_16431, 0))
                            __active_16432_stored_16470 = glam_dimension_size(__active_16432_alt_16464, 0)
                            __active_16432_use_dense_16467 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_use_dense_16467, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, D, ) = kernel_a15fd95f55be4f3694708cebf365941d(__active_16432_stored_16470, __active_16432_alt_16464, __D_bucket_16395_prev_16431, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, D, __active_16432_use_dense_16467)
                            __active_16432_stored_16470 = glam_release!(__active_16432_stored_16470, glam_args)
                            if __active_16432_use_dense_16467[]
                                _active_16432 = glam_release!(_active_16432, glam_args)
                                _active_16432 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16432_alt_16464, 0), ))
                                (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_use_dense_16467, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, D, ) = kernel_fe518edd9d494d44b0b2144707fb69b4(__active_16432_alt_16464, __D_bucket_16395_prev_16431, __active_16432_use_dense_16467, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _start_16394, D, _active_16432, finch_size(__active_16432_alt_16464, 0))
                            end
                        end
                        __active_16432_in_dense_16466 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, __active_16432_use_dense_16467, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, D, ) = kernel_d4612a995fe54227a2d519c30a7ed664(__active_16432_use_dense_16467, __D_bucket_16395_prev_16431, __active_16432_alt_16464, _D_bucket_16395, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, D, __active_16432_in_dense_16466)
                        if __active_16432_use_dense_16467[]
                            __active_16432_use_dense_16467 = glam_release!(__active_16432_use_dense_16467, glam_args)
                            _D_reached_heavy_16422 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_16402, 1), ))
                            (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_reached_heavy_16422, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, D, ) = kernel_695738a004364873881c840e24dde807(_active_16432, _D_bucket_16395, __D_bucket_16395_prev_16431, _G_H_16402, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_L_16399, _active_16430, _bucket_16415, _delta_16393, _start_16394, D, _D_reached_heavy_16422, finch_size(_active_16432, 0), finch_size(_G_H_16402, 1))
                            _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                        else
                            __active_16432_use_dense_16467 = glam_release!(__active_16432_use_dense_16467, glam_args)
                            _D_reached_heavy_16422 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_16402, 1), ))
                            (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _D_reached_heavy_16422, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, D, ) = kernel_1597ead456a040f7b483a1865adcc267(__active_16432_alt_16464, _D_bucket_16395, __D_bucket_16395_prev_16431, _G_H_16402, __active_16432_in_dense_16466, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _delta_16393, _start_16394, D, _D_reached_heavy_16422, finch_size(__active_16432_alt_16464, 0), finch_size(_G_H_16402, 1))
                            _D_bucket_16395 = glam_release!(_D_bucket_16395, glam_args)
                        end
                        _remaining_16416 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16425 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _bucket_16415, _condition_16425, _delta_16393, _start_16394, D, ) = kernel_daf748683bb14982877f3f52b08fae52(D, _D_reached_heavy_16422, _bucket_16415, _start_16394, _delta_16393, __D_bucket_16395_prev_16431, __active_16432_alt_16464, __active_16432_in_dense_16466, _G_H_16402, _G_L_16399, _active_16430, _active_16432, _remaining_16416, _condition_16425, finch_size(D, 0), finch_size(_D_reached_heavy_16422, 0))
                        _D_reached_heavy_16422 = glam_release!(_D_reached_heavy_16422, glam_args)
                        _remaining_16416 = glam_release!(_remaining_16416, glam_args)
                    end
                    _condition_16425 = glam_release!(_condition_16425, glam_args)
                    break
                end
                _condition_16425 = glam_release!(_condition_16425, glam_args)
                __active_16432_in_alt_16471 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_16432_in_alt_16471, D, ) = kernel_6fb38a019e624b3fb6519d148a429eea(__active_16432_in_dense_16466, D, __active_16432_in_alt_16471)
                __D_bucket_16395_prev_16431 = glam_release!(__D_bucket_16395_prev_16431, glam_args)
                __active_16432_alt_16464 = glam_release!(__active_16432_alt_16464, glam_args)
                __active_16432_in_dense_16466 = glam_release!(__active_16432_in_dense_16466, glam_args)
                _G_H_16402 = glam_release!(_G_H_16402, glam_args)
                _G_L_16399 = glam_release!(_G_L_16399, glam_args)
                _active_16430 = glam_release!(_active_16430, glam_args)
                _active_16432 = glam_release!(_active_16432, glam_args)
                _bucket_16415 = glam_release!(_bucket_16415, glam_args)
                _delta_16393 = glam_release!(_delta_16393, glam_args)
                _start_16394 = glam_release!(_start_16394, glam_args)
                if __active_16432_in_alt_16471[]
                    __active_16432_in_alt_16471 = glam_release!(__active_16432_in_alt_16471, glam_args)
                else
                    __active_16432_in_alt_16471 = glam_release!(__active_16432_in_alt_16471, glam_args)
                end
                break
            end
            _condition_16425 = glam_release!(_condition_16425, glam_args)
            _G_H_16402 = glam_release!(_G_H_16402, glam_args)
            _G_L_16399 = glam_release!(_G_L_16399, glam_args)
            _bucket_16415 = glam_release!(_bucket_16415, glam_args)
            _delta_16393 = glam_release!(_delta_16393, glam_args)
            _start_16394 = glam_release!(_start_16394, glam_args)
        end
    else
        _condition_16428 = glam_release!(_condition_16428, glam_args)
        _changed_16526 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _changed_16526, D, G, ) = kernel_a043cbbb999b4869b9495a909156abac(__active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, D, G, _changed_16526)
        while _changed_16526[]
            _changed_16526 = glam_release!(_changed_16526, glam_args)
            _D_prev_16433 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_16439 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_prev_16433, _init_arg_16439, D, G, ) = kernel_81232c50fb8844eea6c9bdd1a21744ae(D, __active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, G, _D_prev_16433, _init_arg_16439, finch_size(D, 0))
            _active_16434 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16439[]))), Int(_init_arg_16439[])))
            _init_arg_16439 = glam_release!(_init_arg_16439, glam_args)
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_16473 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_prev_16433, _init_arg_16473, D, G, ) = kernel_c3f0d347dbf540cd99a509291573ca7d(D, G, _active_16434, __active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_prev_16433, D_new, _init_arg_16473, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _active_16434 = glam_release!(_active_16434, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_16434_alt_16472 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16473[]))), Int(_init_arg_16473[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16473[])), Finch.PlusOneVector(Int64[])))
            _init_arg_16473 = glam_release!(_init_arg_16473, glam_args)
            __active_16434_in_dense_16474 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_16506 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_16434_alt_16472, __active_16434_in_dense_16474, __active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_prev_16433, _changed_16506, D, G, ) = kernel_95e6a33e96de4d6f91374574f7bc8596(__active_16434_alt_16472, __active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_prev_16433, D, G, __active_16434_in_dense_16474, _changed_16506)
            while _changed_16506[]
                _changed_16506 = glam_release!(_changed_16506, glam_args)
                _active_16434 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16433, 0), ))
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16433, 0), ))
                _changed_16480 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_16434_alt_16472, __active_16434_in_dense_16474, __active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_prev_16433, _active_16434, _changed_16480, D, D_new, G, ) = kernel_eb985905c8b844a5a2cc99af4bbac518(_D_prev_16433, D, G, __active_16434_alt_16472, __active_16434_in_dense_16474, __active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _active_16434, D_new, _changed_16480, finch_size(_D_prev_16433, 0), finch_size(G, 1), finch_size(_active_16434, 0), finch_size(D_new, 0))
                while _changed_16480[]
                    _changed_16480 = glam_release!(_changed_16480, glam_args)
                    ___active_16434_alt_16472_prev_16481 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_16434_alt_16472, 0), ))
                    ___active_16434_in_dense_16474_prev_16484 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_16434_nnz_16477_prev_16486 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    ___active_16434_stored_16478_prev_16488 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    ___active_16434_to_sparse_16476_prev_16490 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_16434_use_dense_16475_prev_16492 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_prev_16433_prev_16494 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16433, 0), ))
                    __active_16434_prev_16497 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_16434, 0), ))
                    _D_prev_16500 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_new_prev_16503 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D_new, 0), ))
                    (___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_alt_16472, __active_16434_in_dense_16474, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_stored_16478, __active_16434_to_sparse_16476, _D_new_prev_16503, _D_prev_16433, _D_prev_16500, _active_16434, D, G, ) = kernel_deae33823a774ec58cbde79056194c8a(__active_16434_alt_16472, __active_16434_in_dense_16474, __active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_prev_16433, _active_16434, D, D_new, G, ___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_prev_16497, _D_prev_16500, _D_new_prev_16503, finch_size(__active_16434_alt_16472, 0), finch_size(_D_prev_16433, 0), finch_size(_active_16434, 0), finch_size(D, 0), finch_size(D_new, 0))
                    D_new = glam_release!(D_new, glam_args)
                    if __active_16434_in_dense_16474[]
                        __active_16434_in_dense_16474 = glam_release!(__active_16434_in_dense_16474, glam_args)
                        _active_16434 = glam_release!(_active_16434, glam_args)
                        _active_16434 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16433, 0), ))
                        __active_16434_nnz_16477 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_16434_use_dense_16475 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_16434_to_sparse_16476 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_alt_16472, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_new_prev_16503, _D_prev_16433, _D_prev_16500, _active_16434, D, G, ) = kernel_06f8943a0a824a199b7158c91da3c6aa(_D_prev_16433, D, ___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_alt_16472, __active_16434_prev_16497, __active_16434_stored_16478, _D_new_prev_16503, _D_prev_16500, G, _active_16434, __active_16434_nnz_16477, __active_16434_use_dense_16475, __active_16434_to_sparse_16476, finch_size(_D_prev_16433, 0), finch_size(_active_16434, 0))
                        if __active_16434_to_sparse_16476[]
                            __active_16434_alt_16472 = glam_release!(__active_16434_alt_16472, glam_args)
                            __active_16434_alt_16472 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16434, 0), ))
                            (___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_alt_16472, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_new_prev_16503, _D_prev_16433, _D_prev_16500, _active_16434, D, G, ) = kernel_c510c9d2fe4a4ec8b1d947c5a8784d03(_active_16434, ___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_new_prev_16503, _D_prev_16433, _D_prev_16500, D, G, __active_16434_alt_16472, finch_size(_active_16434, 0))
                        end
                    else
                        __active_16434_in_dense_16474 = glam_release!(__active_16434_in_dense_16474, glam_args)
                        __active_16434_alt_16472 = glam_release!(__active_16434_alt_16472, glam_args)
                        __active_16434_alt_16472 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_16433, 0), ))
                        (___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_alt_16472, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_to_sparse_16476, _D_new_prev_16503, _D_prev_16433, _D_prev_16500, _active_16434, D, G, ) = kernel_e368b1d1c54f440581ca71a8a78f1370(_D_prev_16433, D, ___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_to_sparse_16476, _D_new_prev_16503, _D_prev_16500, _active_16434, G, __active_16434_alt_16472, finch_size(_D_prev_16433, 0))
                        __active_16434_stored_16478 = glam_dimension_size(__active_16434_alt_16472, 0)
                        __active_16434_use_dense_16475 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_alt_16472, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_new_prev_16503, _D_prev_16433, _D_prev_16500, _active_16434, D, G, ) = kernel_86a10aa36bc046efa0b952626cd045c2(__active_16434_stored_16478, __active_16434_alt_16472, ___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_to_sparse_16476, _D_new_prev_16503, _D_prev_16433, _D_prev_16500, _active_16434, D, G, __active_16434_use_dense_16475)
                        if __active_16434_use_dense_16475[]
                            _active_16434 = glam_release!(_active_16434, glam_args)
                            _active_16434 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16434_alt_16472, 0), ))
                            (___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_alt_16472, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_new_prev_16503, _D_prev_16433, _D_prev_16500, _active_16434, D, G, ) = kernel_b10374f6734f4a3cad268704c52a41bb(__active_16434_alt_16472, ___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_new_prev_16503, _D_prev_16433, _D_prev_16500, D, G, _active_16434, finch_size(__active_16434_alt_16472, 0))
                        end
                    end
                    __active_16434_in_dense_16474 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_alt_16472, __active_16434_in_dense_16474, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_new_prev_16503, _D_prev_16433, _D_prev_16500, _active_16434, D, G, ) = kernel_8ef6c133798b46cda4464e6eb615d779(__active_16434_use_dense_16475, ___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_alt_16472, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_stored_16478, __active_16434_to_sparse_16476, _D_new_prev_16503, _D_prev_16433, _D_prev_16500, _active_16434, D, G, __active_16434_in_dense_16474)
                    if __active_16434_use_dense_16475[]
                        D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_alt_16472, __active_16434_in_dense_16474, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_new_prev_16503, _D_prev_16433, _D_prev_16500, _active_16434, D, D_new, G, ) = kernel_690a6e1fa4e0496e99de1caee26b1bbe(_active_16434, D, _D_prev_16433, G, ___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_alt_16472, __active_16434_in_dense_16474, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_new_prev_16503, _D_prev_16500, D_new, finch_size(_active_16434, 0), finch_size(G, 1))
                    else
                        D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_alt_16472, __active_16434_in_dense_16474, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_new_prev_16503, _D_prev_16433, _D_prev_16500, _active_16434, D, D_new, G, ) = kernel_e7dd6bdcf6b7457a8127146bb9f023d4(__active_16434_alt_16472, D, _D_prev_16433, G, ___active_16434_alt_16472_prev_16481, ___active_16434_in_dense_16474_prev_16484, ___active_16434_nnz_16477_prev_16486, ___active_16434_stored_16478_prev_16488, ___active_16434_to_sparse_16476_prev_16490, ___active_16434_use_dense_16475_prev_16492, __D_prev_16433_prev_16494, __active_16434_in_dense_16474, __active_16434_nnz_16477, __active_16434_prev_16497, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_new_prev_16503, _D_prev_16500, _active_16434, D_new, finch_size(__active_16434_alt_16472, 0), finch_size(G, 1))
                    end
                    ___active_16434_alt_16472_changed_16483 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_16434_in_dense_16474_changed_16485 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_16434_nnz_16477_changed_16487 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_16434_stored_16478_changed_16489 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_16434_to_sparse_16476_changed_16491 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_16434_use_dense_16475_changed_16493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_prev_16433_changed_16496 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_16434_changed_16499 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_16502 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_new_changed_16505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_16480 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16434_alt_16472, __active_16434_in_dense_16474, __active_16434_nnz_16477, __active_16434_stored_16478, __active_16434_to_sparse_16476, __active_16434_use_dense_16475, _D_prev_16433, _active_16434, _changed_16480, D, D_new, G, ) = kernel_85ff132a9b3e4842b8fd378d558c3eac(D, D_new, __active_16434_alt_16472, ___active_16434_alt_16472_prev_16481, __active_16434_in_dense_16474, ___active_16434_in_dense_16474_prev_16484, __active_16434_nnz_16477, ___active_16434_nnz_16477_prev_16486, __active_16434_stored_16478, ___active_16434_stored_16478_prev_16488, __active_16434_to_sparse_16476, ___active_16434_to_sparse_16476_prev_16490, __active_16434_use_dense_16475, ___active_16434_use_dense_16475_prev_16492, _D_prev_16433, __D_prev_16433_prev_16494, _active_16434, __active_16434_prev_16497, _D_prev_16500, _D_new_prev_16503, G, ___active_16434_alt_16472_changed_16483, ___active_16434_in_dense_16474_changed_16485, ___active_16434_nnz_16477_changed_16487, ___active_16434_stored_16478_changed_16489, ___active_16434_to_sparse_16476_changed_16491, ___active_16434_use_dense_16475_changed_16493, __D_prev_16433_changed_16496, __active_16434_changed_16499, _D_changed_16502, _D_new_changed_16505, _changed_16480, finch_size(D, 0), finch_size(D_new, 0), finch_size(__active_16434_alt_16472, 0), finch_size(_D_prev_16433, 0), finch_size(_active_16434, 0))
                    ___active_16434_alt_16472_changed_16483 = glam_release!(___active_16434_alt_16472_changed_16483, glam_args)
                    ___active_16434_alt_16472_prev_16481 = glam_release!(___active_16434_alt_16472_prev_16481, glam_args)
                    ___active_16434_in_dense_16474_changed_16485 = glam_release!(___active_16434_in_dense_16474_changed_16485, glam_args)
                    ___active_16434_in_dense_16474_prev_16484 = glam_release!(___active_16434_in_dense_16474_prev_16484, glam_args)
                    ___active_16434_nnz_16477_changed_16487 = glam_release!(___active_16434_nnz_16477_changed_16487, glam_args)
                    ___active_16434_nnz_16477_prev_16486 = glam_release!(___active_16434_nnz_16477_prev_16486, glam_args)
                    ___active_16434_stored_16478_changed_16489 = glam_release!(___active_16434_stored_16478_changed_16489, glam_args)
                    ___active_16434_stored_16478_prev_16488 = glam_release!(___active_16434_stored_16478_prev_16488, glam_args)
                    ___active_16434_to_sparse_16476_changed_16491 = glam_release!(___active_16434_to_sparse_16476_changed_16491, glam_args)
                    ___active_16434_to_sparse_16476_prev_16490 = glam_release!(___active_16434_to_sparse_16476_prev_16490, glam_args)
                    ___active_16434_use_dense_16475_changed_16493 = glam_release!(___active_16434_use_dense_16475_changed_16493, glam_args)
                    ___active_16434_use_dense_16475_prev_16492 = glam_release!(___active_16434_use_dense_16475_prev_16492, glam_args)
                    __D_prev_16433_changed_16496 = glam_release!(__D_prev_16433_changed_16496, glam_args)
                    __D_prev_16433_prev_16494 = glam_release!(__D_prev_16433_prev_16494, glam_args)
                    __active_16434_changed_16499 = glam_release!(__active_16434_changed_16499, glam_args)
                    __active_16434_prev_16497 = glam_release!(__active_16434_prev_16497, glam_args)
                    _D_changed_16502 = glam_release!(_D_changed_16502, glam_args)
                    _D_new_changed_16505 = glam_release!(_D_new_changed_16505, glam_args)
                    _D_new_prev_16503 = glam_release!(_D_new_prev_16503, glam_args)
                    _D_prev_16500 = glam_release!(_D_prev_16500, glam_args)
                end
                _changed_16480 = glam_release!(_changed_16480, glam_args)
                break
            end
            _changed_16506 = glam_release!(_changed_16506, glam_args)
            __active_16434_in_alt_16479 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_16434_in_alt_16479, D, ) = kernel_6fb38a019e624b3fb6519d148a429eea(__active_16434_in_dense_16474, D, __active_16434_in_alt_16479)
            __active_16434_alt_16472 = glam_release!(__active_16434_alt_16472, glam_args)
            __active_16434_in_dense_16474 = glam_release!(__active_16434_in_dense_16474, glam_args)
            _D_prev_16433 = glam_release!(_D_prev_16433, glam_args)
            _active_16434 = glam_release!(_active_16434, glam_args)
            D_new = glam_release!(D_new, glam_args)
            if __active_16434_in_alt_16479[]
                __active_16434_in_alt_16479 = glam_release!(__active_16434_in_alt_16479, glam_args)
            else
                __active_16434_in_alt_16479 = glam_release!(__active_16434_in_alt_16479, glam_args)
            end
            break
        end
        _changed_16526 = glam_release!(_changed_16526, glam_args)
    end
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
