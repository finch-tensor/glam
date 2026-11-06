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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#22317 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#22318 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#22318, D, G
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
    Finch.@finch_kernel function kernel_9dd0e53db1644671be479b2c5d392fe6(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#22282 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22283 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#22278, #init_arg#22282, #init_arg#22283, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_7194e7170fb34369a192a2cfefbaf72d(v0,v1,v2,v3,v4,v5,v6,v7)
        v2[] <<Finch.initwrite(0.0)>>= 2.0
        v3 .= Inf
        for v10 = 1:v6
            for v11 = 1:v7
                v3[] <<min>>= v0[v11,v10]
            end
        end
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v5[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v4,v5,v3,v0,v1
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#22292 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#22316 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#22280, #condition#22316, #delta#22278, #start#22279, D, G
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
    Finch.@finch_kernel function kernel_b1f5f2a5aa4d4a12a0b77b84a8aa8a95(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#22294 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22302 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22325 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22326 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#22293, #condition#22302, #delta#22278, #init_arg#22325, #init_arg#22326, #start#22279, D, G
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
    Finch.@finch_kernel function kernel_94eb24adad0d4be59747b09eb0e9f152(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5[] <<Finch.initwrite(0)>>= 0
        v6[] <<Finch.initwrite(0)>>= 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v9[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v5,v7,v1,v8,v9,v2,v3,v4
    end
end)

# block kernel 4
# arguments: #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#22296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#22295 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22301 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#22280, #active#22319, #bucket#22293, #condition#22301, #delta#22278, #hi#22297, #lo#22296, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_e9ae44620ca042f08a1f275bd1d7fff1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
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
        return v8,v4,v1,v10,v2,v7,v6,v0,v3,v5
    end
end)

# block kernel 5
# arguments: #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22298 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#22295 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22301 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22336 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22337 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#22280, #D_bucket_prev#22281, #active#22319, #bucket#22293, #condition#22301, #delta#22278, #hi#22297, #init_arg#22336, #init_arg#22337, #lo#22296, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = 1
        v16 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v23 = 1
        v24 = 1
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_13af5b68fa5d444b89f7006ff8ddd339(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v19,v20,v23,v24,v25,v26)
        v10 .= Inf
        for v27 = 1:v23
            for v28 = 1:v24
                if !isequal(v9[v28,v27],Inf)
                    for v29 = 1:v18
                        if !isequal((v9[v28,v27] + v1[v29,v28]),Inf)
                            v10[v29,v27] <<min>>= (v9[v28,v27] + v1[v29,v28])
                        end
                    end
                end
            end
        end
        for v30 = 1:v25
            for v31 = 1:v26
                v2[v31,v30] <<min>>= v10[v31,v30]
            end
        end
        v0 .= Inf
        for v32 = 1:v19
            for v33 = 1:v20
                v0[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v33,v32] >= v3[]),(v2[v33,v32] < v4[])),v2[v33,v32],Inf)
            end
        end
        v11 .= 0
        for v34 = 1:v15
            for v35 = 1:v16
                v11[] += !isequal(v0[v35,v34],v9[v35,v34])
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        v13[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        v14[] <<Finch.initwrite(0)>>= finch_size(v5,1)
        return v0,v9,v5,v6,v12,v7,v4,v13,v14,v3,v8,v2,v1
    end
end)

# block kernel 6
# arguments: ##active#22319_alt#22335 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22301 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_in_dense#22338 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22319_alt#22335, ##active#22319_in_dense#22338, #D_bucket#22280, #D_bucket_prev#22281, #active#22319, #bucket#22293, #condition#22301, #delta#22278, #hi#22297, #lo#22296, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fcb8938a71cb402497abfc4af67fe8ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 7
# arguments: #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22319_alt#22335 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_in_dense#22338 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22298 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#22295 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22301 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22319_alt#22335, ##active#22319_in_dense#22338, #D_bucket#22280, #D_bucket_prev#22281, #active#22319, #bucket#22293, #condition#22301, #delta#22278, #hi#22297, #lo#22296, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v25 = 1
        v26 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_ce19317da1724e10bf61b98872d0ad49(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v21,v22,v25,v26,v27,v28)
        v11 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                v11[v30,v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v30,v29],v1[v30,v29]),v1[v30,v29],Inf)
            end
        end
        for v31 = 1:v25
            for v32 = 1:v26
                if !isequal(v11[v32,v31],Inf)
                    v0[v32,v31] := v1[v32,v31]
                end
            end
        end
        v12 .= Inf
        for v33 = 1:v25
            for v34 = 1:v26
                if !isequal(v11[v34,v33],Inf)
                    for v35 = 1:v20
                        if !isequal((v11[v34,v33] + v2[v35,v34]),Inf)
                            v12[v35,v33] <<min>>= (v11[v34,v33] + v2[v35,v34])
                        end
                    end
                end
            end
        end
        for v36 = 1:v27
            for v37 = 1:v28
                v3[v37,v36] <<min>>= v12[v37,v36]
            end
        end
        v1 .= Inf
        for v38 = 1:v21
            for v39 = 1:v22
                v1[v39,v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v39,v38] >= v4[]),(v3[v39,v38] < v5[])),v3[v39,v38],Inf)
            end
        end
        v13 .= 0
        for v40 = 1:v17
            for v41 = 1:v18
                v13[] += !isequal(v1[v41,v40],v0[v41,v40])
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v6,v7,v1,v0,v11,v8,v14,v9,v5,v4,v10,v3,v2
    end
end)

# block kernel 8
# arguments: #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_alt#22335 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_nnz#22341 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22319_use_dense#22339 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22319_to_sparse#22340 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22319_alt#22335, ##active#22319_to_sparse#22340, ##active#22319_use_dense#22339, #D_bucket#22280, #D_bucket_prev#22281, #active#22319, #bucket#22293, #delta#22278, #hi#22297, #lo#22296, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_f09aa9050ff24389b076f2f061bdc1a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v24,v25)
        v10 .= Inf
        for v26 = 1:v14
            for v27 = 1:v15
                v10[v27,v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v27,v26],v1[v27,v26]),v1[v27,v26],Inf)
            end
        end
        v11 .= 0
        for v28 = 1:v24
            for v29 = 1:v25
                v11[] += !isequal(v10[v29,v28],Inf)
            end
        end
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v13,v12,v1,v0,v10,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 9
# arguments: #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_use_dense#22339 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_alt#22335 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22319_alt#22335, ##active#22319_use_dense#22339, #D_bucket#22280, #D_bucket_prev#22281, #active#22319, #bucket#22293, #delta#22278, #hi#22297, #lo#22296, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_ea7b3844ec88449483c750cca3520788(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                if !isequal(v0[v25,v24],Inf)
                    v11[v25,v24] <<Finch.initwrite(Inf)>>= v0[v25,v24]
                end
            end
        end
        return v11,v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 10
# arguments: #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_alt#22335 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22319_alt#22335, #D_bucket#22280, #D_bucket_prev#22281, #active#22319, #bucket#22293, #delta#22278, #hi#22297, #lo#22296, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_adb142cb4729421cb267b9a525b6a89a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v23 = 1:v11
            for v24 = 1:v12
                if !isequal(ifelse(!isequal(v0[v24,v23],v1[v24,v23]),v1[v24,v23],Inf),Inf)
                    v10[v24,v23] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24,v23],v1[v24,v23]),v1[v24,v23],Inf)
                end
            end
        end
        return v10,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 11
# arguments: ##active#22319_stored#22342 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22319_alt#22335 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_use_dense#22339 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22319_alt#22335, ##active#22319_use_dense#22339, #D_bucket#22280, #D_bucket_prev#22281, #active#22319, #bucket#22293, #delta#22278, #hi#22297, #lo#22296, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_870843e75cfa4df982b6b06437b75397(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 12
# arguments: ##active#22319_alt#22335 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_use_dense#22339 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22319_alt#22335, ##active#22319_use_dense#22339, #D_bucket#22280, #D_bucket_prev#22281, #active#22319, #bucket#22293, #delta#22278, #hi#22297, #lo#22296, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_cb6952601b6748e287e609aa2d4f348b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                v11[v25,v24] <<Finch.initwrite(Inf)>>= v0[v25,v24]
            end
        end
        return v0,v1,v2,v3,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 13
# arguments: ##active#22319_use_dense#22339 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22319_alt#22335 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_in_dense#22338 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22319_alt#22335, ##active#22319_in_dense#22338, ##active#22319_use_dense#22339, #D_bucket#22280, #D_bucket_prev#22281, #active#22319, #bucket#22293, #delta#22278, #hi#22297, #lo#22296, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8d40b5b946424721b9366bc79520946e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 14
# arguments: #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_alt#22335 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_in_dense#22338 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22298 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22319_alt#22335, ##active#22319_in_dense#22338, #D_bucket_prev#22281, #D_reached#22298, #active#22319, #bucket#22293, #delta#22278, #hi#22297, #lo#22296, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_9a4eaaec3abb404d8fa4ea19c0fdb044(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v0[v28,v27],Inf)
                    v2[v28,v27] := v1[v28,v27]
                end
            end
        end
        v12 .= Inf
        for v29 = 1:v13
            for v30 = 1:v14
                if !isequal(v0[v30,v29],Inf)
                    for v31 = 1:v20
                        if !isequal((v0[v30,v29] + v3[v31,v30]),Inf)
                            v12[v31,v29] <<min>>= (v0[v30,v29] + v3[v31,v30])
                        end
                    end
                end
            end
        end
        return v4,v5,v2,v12,v0,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 15
# arguments: ##active#22319_alt#22335 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_in_dense#22338 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22298 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22319_alt#22335, ##active#22319_in_dense#22338, #D_bucket_prev#22281, #D_reached#22298, #active#22319, #bucket#22293, #delta#22278, #hi#22297, #lo#22296, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_1d91981d4731471c98f1c62c45104849(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v0[v28,v27],Inf)
                    v2[v28,v27] := v1[v28,v27]
                end
            end
        end
        v12 .= Inf
        for v29 = 1:v13
            for v30 = 1:v14
                if !isequal(v0[v30,v29],Inf)
                    for v31 = 1:v20
                        if !isequal((v0[v30,v29] + v3[v31,v30]),Inf)
                            v12[v31,v29] <<min>>= (v0[v30,v29] + v3[v31,v30])
                        end
                    end
                end
            end
        end
        return v0,v4,v2,v12,v5,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22298 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#22296 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_alt#22335 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_in_dense#22338 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#22295 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22301 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22319_alt#22335, ##active#22319_in_dense#22338, #D_bucket#22280, #D_bucket_prev#22281, #active#22319, #bucket#22293, #condition#22301, #delta#22278, #hi#22297, #lo#22296, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_c9aab8de275b4bc797cda3beb4161161(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v27,v28)
        for v29 = 1:v17
            for v30 = 1:v18
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        v12 .= Inf
        for v31 = 1:v15
            for v32 = 1:v16
                v12[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v32,v31] >= v2[]),(v0[v32,v31] < v3[])),v0[v32,v31],Inf)
            end
        end
        v13 .= 0
        for v33 = 1:v27
            for v34 = 1:v28
                v13[] += !isequal(v12[v34,v33],v4[v34,v33])
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v5,v6,v12,v4,v7,v8,v14,v9,v3,v2,v10,v0,v11
    end
end)

# block kernel 17
# arguments: ##active#22319_in_dense#22338 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22319_alt#22335 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22319_in_alt#22343 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22319_alt#22335, ##active#22319_in_alt#22343, #active#22319, #bucket#22293, #delta#22278, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_80917129e8b348dd8387fc8efa93f5d8(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 18
# arguments: ##active#22319_alt#22335 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #active#22319, #bucket#22293, #delta#22278, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_8f7474edf8bc415e99a8825ad9f61654(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v15 = 1:v7
            for v16 = 1:v8
                v6[v16,v15] <<Finch.initwrite(Inf)>>= v0[v16,v15]
            end
        end
        return v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 19
# arguments: #bucket#22293 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#22294 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22302 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #active#22319, #bucket#22293, #condition#22302, #delta#22278, #start#22279, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_ef3c80512f8f4c64af0f57bcf73f4c6a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v0[] += 1
        v6 .= 0
        for v14 = 1:v8
            for v15 = 1:v9
                v6[] += Finch.and((v1[v15,v14] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v15,v14],Inf))
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v4,v0,v7,v3,v2,v1,v5
    end
end)

# block kernel 20
# arguments: #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#22304 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22315 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#22289, #G_L#22286, #bucket#22303, #condition#22315, #delta#22278, #start#22279, D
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
    Finch.@finch_kernel function kernel_e4f371ad854b43829eb72752decef7e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
        v6[] <<Finch.initwrite(0)>>= 0
        v7[] <<Finch.initwrite(0)>>= 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v5,v4,v6,v8,v0,v2,v3
    end
end)

# block kernel 21
# arguments: #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#22305 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#22280, #G_H#22289, #G_L#22286, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_baf492ffa1ce452c9869982ac559197c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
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

# block kernel 22
# arguments: #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22330 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #bucket#22303, #delta#22278, #hi#22307, #init_arg#22329, #init_arg#22330, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_fcc384ba0c5b4946b580602b974de851(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                v9[v23,v22] <<Finch.initwrite(Inf)>>= v0[v23,v22]
            end
        end
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v0,v9,v1,v2,v3,v4,v5,v10,v11,v6,v7,v8
    end
end)

# block kernel 23
# arguments: #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#22305 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22345 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22346 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #init_arg#22345, #init_arg#22346, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_ba41bc7f93004b81a79de1ce724e882e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v21,v28,v29)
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
        v14[] <<Finch.initwrite(0)>>= finch_size(v6,0)
        v15[] <<Finch.initwrite(0)>>= finch_size(v6,1)
        return v0,v5,v7,v1,v8,v13,v9,v4,v14,v15,v3,v10,v2
    end
end)

# block kernel 24
# arguments: ##active#22320_alt#22344 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22347 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22320_alt#22344, ##active#22320_in_dense#22347, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_464c459dafef4c2ba20f0491cc1cee2b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 25
# arguments: #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22320_alt#22344 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22347 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#22305 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22320_alt#22344, ##active#22320_in_dense#22347, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_3d65de5448e2478a89a8aa7eb641075b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v22,v23,v28,v29,v30,v31)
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

# block kernel 26
# arguments: #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22344 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_nnz#22350 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22320_use_dense#22348 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22320_to_sparse#22349 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22320_alt#22344, ##active#22320_to_sparse#22349, ##active#22320_use_dense#22348, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_9becc2d11b3f4979a49767912135c6da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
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
        v13[] <<Finch.initwrite(false)>>= (v12[] > (0.1 * (finch_size(v11,0) * finch_size(v11,1))))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v2,v14,v13,v1,v0,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 27
# arguments: #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_use_dense#22348 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22344 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22320_alt#22344, ##active#22320_use_dense#22348, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_70dde524aafe4f74afa5f48d7c2997f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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

# block kernel 28
# arguments: #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22344 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22320_alt#22344, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_9c3fe475560c48e6a58e52519e7f3752(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 29
# arguments: ##active#22320_stored#22351 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22320_alt#22344 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_use_dense#22348 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22320_alt#22344, ##active#22320_use_dense#22348, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_c5af143c7b314d6db804c6cfc360dddc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 30
# arguments: ##active#22320_alt#22344 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_use_dense#22348 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22320_alt#22344, ##active#22320_use_dense#22348, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_91f7421b1acd4f459c73de1616d0f0bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v12[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
            end
        end
        return v0,v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 31
# arguments: ##active#22320_use_dense#22348 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22320_alt#22344 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22347 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22320_alt#22344, ##active#22320_in_dense#22347, ##active#22320_use_dense#22348, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_d48877e66f5c4c128fb19c15d73ec732(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 32
# arguments: #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22344 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22347 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22320_alt#22344, ##active#22320_in_dense#22347, #D_bucket_prev#22281, #D_reached#22308, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_0f574485dfca44d293ae91cb27084a23(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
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

# block kernel 33
# arguments: ##active#22320_alt#22344 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22347 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22320_alt#22344, ##active#22320_in_dense#22347, #D_bucket_prev#22281, #D_reached#22308, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_ffd5bb245e244ffd84561d34a6ba1386(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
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

# block kernel 34
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22344 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22347 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#22305 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22320_alt#22344, ##active#22320_in_dense#22347, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_97fd7d19cc29485293adfeba7e236673(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30,v31)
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

# block kernel 35
# arguments: ##active#22320_in_dense#22347 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_alt#22352 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22320_in_alt#22352, #G_H#22289, #G_L#22286, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_c00a324a891b48fbaed95dafb1ccd43f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 36
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#22331 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22332 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#22280_prev#22321, #D_bucket#22280, #G_H#22289, #G_L#22286, #bucket#22303, #delta#22278, #init_arg#22331, #init_arg#22332, #start#22279, D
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
    Finch.@finch_kernel function kernel_25796bb85b744d55affc767b72ee7e81(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18,v19)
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
        v10[] <<Finch.initwrite(0)>>= finch_size(v8,0)
        v11[] <<Finch.initwrite(0)>>= finch_size(v8,1)
        return v9,v8,v3,v4,v5,v6,v10,v11,v7,v0
    end
end)

# block kernel 37
# arguments: #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22311 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#22304 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22315 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22327 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22328 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#22280_prev#22321, #G_H#22289, #G_L#22286, #active#22322, #bucket#22303, #condition#22315, #delta#22278, #init_arg#22327, #init_arg#22328, #start#22279, D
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
    Finch.@finch_kernel function kernel_8a04336d818d48b58883fba9f68915a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v19,v26,v27)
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
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v13[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v6,v1,v7,v8,v3,v11,v5,v12,v13,v4,v2
    end
end)

# block kernel 38
# arguments: #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22315 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#22363 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22364 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#22280_prev#22321, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #condition#22315, #delta#22278, #init_arg#22363, #init_arg#22364, #start#22279, D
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
    Finch.@finch_kernel function kernel_3dfe43d725c64da9ab6f74c0a5dbe794(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v3,v4,v5,v6,v7,v10,v11,v8,v9
    end
end)

# block kernel 39
# arguments: ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22315 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #condition#22315, #delta#22278, #start#22279, D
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
    Finch.@finch_kernel function kernel_d5beaf7b46bc41cd999f9a9f6d90dd12(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 40
# arguments: #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#22305 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_201e75c13e544555bb6f638897c7333b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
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

# block kernel 41
# arguments: #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#22305 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22354 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22355 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #init_arg#22354, #init_arg#22355, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_193d2c32c9ec49ec89267743ff3f1f3c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v24,v33,v34,v35,v36)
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
        v17[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        v18[] <<Finch.initwrite(0)>>= finch_size(v5,1)
        return v6,v7,v8,v0,v13,v9,v1,v5,v10,v16,v11,v4,v17,v18,v3,v12,v2
    end
end)

# block kernel 42
# arguments: ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22356 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_in_dense#22356, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_63f6701637d148a5857484e9e8a61d83(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 43
# arguments: #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22356 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#22305 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_in_dense#22356, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_54a45634cff94416b364f13918259d55(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v25,v26,v35,v36,v37,v38)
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

# block kernel 44
# arguments: #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_nnz#22359 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22320_use_dense#22357 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22320_to_sparse#22358 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_to_sparse#22358, ##active#22320_use_dense#22357, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_0a7e6cefd4e7479fae0ed1dcbbf52184(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v34,v35)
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
        v16[] <<Finch.initwrite(false)>>= (v15[] > (0.1 * (finch_size(v14,0) * finch_size(v14,1))))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v17,v16,v4,v5,v1,v0,v6,v7,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 45
# arguments: #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_use_dense#22357 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_use_dense#22357, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_55a94646d76b4718b9fffea7983c9467(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 46
# arguments: #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_757dd2bbcdd3422dab8f21a2b5d5d3ab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

# block kernel 47
# arguments: ##active#22320_stored#22360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_use_dense#22357 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_use_dense#22357, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_6dc69114b1bd4d4a92003218585d05c5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 48
# arguments: ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_use_dense#22357 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_use_dense#22357, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_3daba7b0ed1141a7b047edb942c13f08(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                v15[v35,v34] <<Finch.initwrite(Inf)>>= v0[v35,v34]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 49
# arguments: ##active#22320_use_dense#22357 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22356 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_in_dense#22356, ##active#22320_use_dense#22357, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_8dd13cc98892482788cad1c159e580f1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 50
# arguments: #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22356 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_in_dense#22356, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket_prev#22281, #D_reached#22308, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_8c26e38d8a8a4d5b893c81170d6a4ff4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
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

# block kernel 51
# arguments: ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22356 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_in_dense#22356, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket_prev#22281, #D_reached#22308, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_a9701ecf6fa249db927fd40951d28570(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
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

# block kernel 52
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22356 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#22305 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_in_dense#22356, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_43207215461e4fdfa52b98221d338e77(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v37,v38)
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

# block kernel 53
# arguments: ##active#22320_in_dense#22356 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_alt#22361 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_in_alt#22361, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_1524287ccc3a4f62b25989fb685e444a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 54
# arguments: ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #G_H#22289, #G_L#22286, #active#22320, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_66323f6a26554800be462a1d29d63be8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v12[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
            end
        end
        return v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 55
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22311 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#22304 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22315 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #condition#22315, #delta#22278, #start#22279, D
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
    Finch.@finch_kernel function kernel_3b9d1d8502444c5eaadf94b9e047bdbe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v31,v32,v33,v34)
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

# block kernel 56
# arguments: #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#22305 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_aad77d98690d47ccb5dcdfb26a04558b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v30,v31)
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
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

# block kernel 57
# arguments: #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#22305 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22354 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22355 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #init_arg#22354, #init_arg#22355, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_cb302dc2acfc49138fc3f44894e15c3e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v24,v25,v36,v37,v38,v39)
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
        v18[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        v19[] <<Finch.initwrite(0)>>= finch_size(v5,1)
        return v6,v7,v8,v0,v14,v9,v1,v5,v10,v11,v17,v12,v4,v18,v19,v3,v13,v2
    end
end)

# block kernel 58
# arguments: ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22356 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_in_dense#22356, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_c8823fa1596645d691f7ac19944a8e5a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] <<Finch.initwrite(false)>>= true
        return v0,v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 59
# arguments: #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22356 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#22305 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_in_dense#22356, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_33195c7add1f40b29a1ec2e5777fcaae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v26,v27,v38,v39,v40,v41)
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

# block kernel 60
# arguments: #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_nnz#22359 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22320_use_dense#22357 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22320_to_sparse#22358 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_to_sparse#22358, ##active#22320_use_dense#22357, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_750a2022ba234da090634e8deecc4cef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v37,v38)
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
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * (finch_size(v15,0) * finch_size(v15,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v18,v17,v4,v5,v1,v0,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 61
# arguments: #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_use_dense#22357 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_use_dense#22357, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_6cff15deebfa4bb9973a1e1f302d3444(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

# block kernel 62
# arguments: #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_d858287f23a74e3a9a3ad3fcec414a14(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 63
# arguments: ##active#22320_stored#22360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_use_dense#22357 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_use_dense#22357, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_10784377744a4c06b521fbfe209a247d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 64
# arguments: ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_use_dense#22357 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_use_dense#22357, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_19e3d72f7f0d4a5987ef05bd952aadf9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                v16[v38,v37] <<Finch.initwrite(Inf)>>= v0[v38,v37]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 65
# arguments: ##active#22320_use_dense#22357 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22356 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_in_dense#22356, ##active#22320_use_dense#22357, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_36ea989ef30e46ad899e988db2e8e145(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 66
# arguments: #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22356 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_in_dense#22356, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket_prev#22281, #D_reached#22308, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_7bcf83fe105b4503b282f9abc7c72edb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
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

# block kernel 67
# arguments: ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22356 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_in_dense#22356, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket_prev#22281, #D_reached#22308, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_31b99304a83d449b877e4c23a15a6ec1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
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

# block kernel 68
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22308 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_dense#22356 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#22305 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22314 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_in_dense#22356, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #D_bucket_prev#22281, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #condition#22314, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_2000922ad7e543539155b09a2ecc8463(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v40,v41)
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

# block kernel 69
# arguments: ##active#22320_in_dense#22356 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22320_in_alt#22361 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22320_alt#22353, ##active#22320_in_alt#22361, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_2ccd5aa00a9e45b7a917cd47821dd189(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 70
# arguments: ##active#22320_alt#22353 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #hi#22307, #lo#22306, #start#22279, D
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
    Finch.@finch_kernel function kernel_323a995a25d94591af9df3e162b1316a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                v13[v31,v30] <<Finch.initwrite(Inf)>>= v0[v31,v30]
            end
        end
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 71
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22306 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_bucket#22280, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #start#22279, D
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
    Finch.@finch_kernel function kernel_5e3ec360fc2f4d9ca809df62581b5239(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                v13[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v31,v30] >= v1[]),(v0[v31,v30] < v2[])),v0[v31,v30],Inf)
            end
        end
        return v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v0
    end
end)

# block kernel 72
# arguments: ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_nnz#22368 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22322_use_dense#22366 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22322_to_sparse#22367 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_to_sparse#22367, ##active#22322_use_dense#22366, #D_bucket#22280, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #start#22279, D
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
    Finch.@finch_kernel function kernel_e7d3d98720c44137b5119da9319a230e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v29)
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
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v2,v13,v12,v1,v3,v4,v5,v10,v6,v7,v8,v9
    end
end)

# block kernel 73
# arguments: #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_use_dense#22366 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_use_dense#22366, #D_bucket#22280, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #start#22279, D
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
    Finch.@finch_kernel function kernel_8a14026223ff48cebe16be62feef8092(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 74
# arguments: ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, #D_bucket#22280, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #start#22279, D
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
    Finch.@finch_kernel function kernel_a7333d81645e491ca2157d665bf3abef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 75
# arguments: ##active#22322_stored#22369 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_use_dense#22366 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_use_dense#22366, #D_bucket#22280, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #start#22279, D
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
    Finch.@finch_kernel function kernel_350ce99d991e445883d5054d82fc367b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 76
# arguments: ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_use_dense#22366 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_use_dense#22366, #D_bucket#22280, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #start#22279, D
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
    Finch.@finch_kernel function kernel_7f8de48ea4fd43e5abf50201f4985542(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(Inf)>>= v0[v29,v28]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 77
# arguments: ##active#22322_use_dense#22366 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_in_dense#22365, ##active#22322_use_dense#22366, #D_bucket#22280, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #start#22279, D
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
    Finch.@finch_kernel function kernel_56244a1f70fc45a6aeb8295358c2796f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 78
# arguments: #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22311 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_reached_heavy#22311, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #start#22279, D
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
    Finch.@finch_kernel function kernel_917e8334101f4f11bf31b64d14efebcf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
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

# block kernel 79
# arguments: ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22280 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22311 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #D_reached_heavy#22311, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #delta#22278, #start#22279, D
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
    Finch.@finch_kernel function kernel_c18dc2d46e3e4817984863716db5e38c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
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

# block kernel 80
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22311 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#22303 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#22279 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#22278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22280_prev#22321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_alt#22362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22289 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22322 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#22304 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22315 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22280_prev#22321, ##active#22322_alt#22362, ##active#22322_in_dense#22365, #G_H#22289, #G_L#22286, #active#22320, #active#22322, #bucket#22303, #condition#22315, #delta#22278, #start#22279, D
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
    Finch.@finch_kernel function kernel_ea393db4d6314c389e564500ebe56d3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 81
# arguments: ##active#22322_in_dense#22365 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22322_in_alt#22370 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22322_in_alt#22370, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_97c80fee1c804db0a2e0797c62e5075b(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 82
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#22398 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#22398, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a8c3b0cec6a84b11bca8c0c27e0e23b4(v0,v1,v2)
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 83
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22323 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#22333 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22334 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#22323, #init_arg#22333, #init_arg#22334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_6162c197be454b6aa37569f8f6e1773e(v0,v1,v2,v3,v4,v5,v6)
        v2 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v2[v12,v11] <<Finch.initwrite(Inf)>>= v0[v12,v11]
            end
        end
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v3,v4,v0,v1
    end
end)

# block kernel 84
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22324 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22323 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#22372 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22373 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#22323, #init_arg#22372, #init_arg#22373, D, G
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
    Finch.@finch_kernel function kernel_db1c63e66d60440cbb12ca8db0ef08f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v15,v16)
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
        v5[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v6[] <<Finch.initwrite(0)>>= finch_size(v2,1)
        return v3,v5,v6,v0,v1
    end
end)

# block kernel 85
# arguments: ##active#22324_alt#22371 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22323 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_in_dense#22374 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#22389 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22324_alt#22371, ##active#22324_in_dense#22374, #D_prev#22323, #changed#22389, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ed7f9dea50e24c7182e86ec0445e14a3(v0,v1,v2,v3,v4,v5)
        v4[] <<Finch.initwrite(false)>>= true
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 86
# arguments: #D_prev#22323 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_alt#22371 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_in_dense#22374 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#22324 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#22380 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22324_alt#22371, ##active#22324_in_dense#22374, #D_prev#22323, #active#22324, #changed#22380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v13 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_b5d259e1f43a4c4d98b77919ff361506(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v13,v16,v17,v18,v19)
        v5 .= Inf
        for v20 = 1:v8
            for v21 = 1:v9
                v5[v21,v20] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21,v20],v1[v21,v20]),v1[v21,v20],Inf)
            end
        end
        for v22 = 1:v16
            for v23 = 1:v17
                if !isequal(v5[v23,v22],Inf)
                    v0[v23,v22] := v1[v23,v22]
                end
            end
        end
        v6 .= Inf
        for v24 = 1:v16
            for v25 = 1:v17
                if !isequal(v5[v25,v24],Inf)
                    for v26 = 1:v13
                        v6[v26,v24] <<min>>= (v5[v25,v24] + v2[v26,v25])
                    end
                end
            end
        end
        for v27 = 1:v18
            for v28 = 1:v19
                v1[v28,v27] <<min>>= v6[v28,v27]
            end
        end
        v7[] <<Finch.initwrite(false)>>= true
        return v3,v4,v0,v5,v7,v1,v2
    end
end)

# block kernel 87
# arguments: #D_prev#22323 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_alt#22371 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_in_dense#22374 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#22324 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#22323_prev#22381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#22323_prev#22381, ##active#22324_alt#22371, ##active#22324_in_dense#22374, #D_prev#22323, #active#22324, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_5d69d0a5e5674d88af12c95f03cedb55(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
            end
        end
        return v6,v1,v2,v0,v3,v4,v5
    end
end)

# block kernel 88
# arguments: #D_prev#22323 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#22323_prev#22381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_alt#22371 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22324 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_nnz#22377 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22324_use_dense#22375 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22324_to_sparse#22376 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#22323_prev#22381, ##active#22324_alt#22371, ##active#22324_to_sparse#22376, ##active#22324_use_dense#22375, #D_prev#22323, #active#22324, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_e550dccb8e3842519acc686ac70deb3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v19,v20)
        v5 .= Inf
        for v21 = 1:v9
            for v22 = 1:v10
                v5[v22,v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v22,v21],v1[v22,v21]),v1[v22,v21],Inf)
            end
        end
        v6 .= 0
        for v23 = 1:v19
            for v24 = 1:v20
                v6[] += !isequal(v5[v24,v23],Inf)
            end
        end
        v7[] <<Finch.initwrite(false)>>= (v6[] > (0.1 * (finch_size(v5,0) * finch_size(v5,1))))
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v7[])
        return v2,v3,v8,v7,v0,v5,v1,v4
    end
end)

# block kernel 89
# arguments: #active#22324 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#22323_prev#22381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_use_dense#22375 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22323 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_alt#22371 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#22323_prev#22381, ##active#22324_alt#22371, ##active#22324_use_dense#22375, #D_prev#22323, #active#22324, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_e65aa04a1f9848fcb6976cd69f8deef8(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                if !isequal(v0[v20,v19],Inf)
                    v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
                end
            end
        end
        return v1,v6,v2,v3,v0,v4,v5
    end
end)

# block kernel 90
# arguments: #D_prev#22323 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#22323_prev#22381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22324 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_alt#22371 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#22323_prev#22381, ##active#22324_alt#22371, #D_prev#22323, #active#22324, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_8d2142dcf0304abeb61de2c783fd97b7(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= Inf
        for v18 = 1:v6
            for v19 = 1:v7
                if !isequal(ifelse(!isequal(v0[v19,v18],v1[v19,v18]),v1[v19,v18],Inf),Inf)
                    v5[v19,v18] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v19,v18],v1[v19,v18]),v1[v19,v18],Inf)
                end
            end
        end
        return v2,v5,v0,v3,v1,v4
    end
end)

# block kernel 91
# arguments: ##active#22324_stored#22378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22324_alt#22371 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#22323_prev#22381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22323 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22324 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_use_dense#22375 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#22323_prev#22381, ##active#22324_alt#22371, ##active#22324_use_dense#22375, #D_prev#22323, #active#22324, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_475a0c4a49c74f50b01861e8a840e9f2(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v7,v3,v4,v5,v6
    end
end)

# block kernel 92
# arguments: ##active#22324_alt#22371 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#22323_prev#22381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_use_dense#22375 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22323 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22324 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#22323_prev#22381, ##active#22324_alt#22371, ##active#22324_use_dense#22375, #D_prev#22323, #active#22324, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_dd535863385c4808a55c9326565e8dd3(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
            end
        end
        return v1,v0,v2,v3,v6,v4,v5
    end
end)

# block kernel 93
# arguments: ##active#22324_use_dense#22375 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22323_prev#22381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_alt#22371 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22323 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22324 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_in_dense#22374 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#22323_prev#22381, ##active#22324_alt#22371, ##active#22324_in_dense#22374, ##active#22324_use_dense#22375, #D_prev#22323, #active#22324, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2354070712cc4bffac6eed564a085b9f(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v7,v0,v3,v4,v5,v6
    end
end)

# block kernel 94
# arguments: #active#22324 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22323 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#22323_prev#22381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_alt#22371 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_in_dense#22374 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#22323_prev#22381, ##active#22324_alt#22371, ##active#22324_in_dense#22374, #D_prev#22323, #active#22324, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_709b0b10cae440e8b50208a3614a52d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        for v22 = 1:v8
            for v23 = 1:v9
                if !isequal(v0[v23,v22],Inf)
                    v2[v23,v22] := v1[v23,v22]
                end
            end
        end
        v7 .= Inf
        for v24 = 1:v8
            for v25 = 1:v9
                if !isequal(v0[v25,v24],Inf)
                    for v26 = 1:v15
                        v7[v26,v24] <<min>>= (v0[v25,v24] + v3[v26,v25])
                    end
                end
            end
        end
        return v4,v5,v6,v2,v0,v1,v7,v3
    end
end)

# block kernel 95
# arguments: ##active#22324_alt#22371 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22323 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#22323_prev#22381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_in_dense#22374 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#22324 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#22323_prev#22381, ##active#22324_alt#22371, ##active#22324_in_dense#22374, #D_prev#22323, #active#22324, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_34cc36d9a2e34a67a40643f42aa9c318(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        for v22 = 1:v8
            for v23 = 1:v9
                if !isequal(v0[v23,v22],Inf)
                    v2[v23,v22] := v1[v23,v22]
                end
            end
        end
        v7 .= Inf
        for v24 = 1:v8
            for v25 = 1:v9
                if !isequal(v0[v25,v24],Inf)
                    for v26 = 1:v15
                        v7[v26,v24] <<min>>= (v0[v25,v24] + v3[v26,v25])
                    end
                end
            end
        end
        return v4,v0,v5,v2,v6,v1,v7,v3
    end
end)

# block kernel 96
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22323 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#22323_prev#22381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_alt#22371 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_in_dense#22374 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#22324 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#22323_changed#22384 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#22388 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#22380 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22324_alt#22371, ##active#22324_in_dense#22374, #D_prev#22323, #active#22324, #changed#22380, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
        v14 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_3f494afe458b4347851c38468d6cea06(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v25 = 1:v13
            for v26 = 1:v14
                v0[v26,v25] <<min>>= v1[v26,v25]
            end
        end
        v8 .= false
        for v27 = 1:v15
            for v28 = 1:v16
                v8[] |= !isequal(v2[v28,v27],v3[v28,v27])
            end
        end
        v9 .= false
        for v29 = 1:v11
            for v30 = 1:v12
                v9[] |= !isequal(v0[v30,v29],v2[v30,v29])
            end
        end
        v10[] <<Finch.initwrite(false)>>= Finch.or(v8[],v9[])
        return v4,v5,v2,v6,v10,v0,v7
    end
end)

# block kernel 97
# arguments: ##active#22324_in_dense#22374 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22324_in_alt#22379 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22324_in_alt#22379, D
# reuses kernel_97c80fee1c804db0a2e0797c62e5075b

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
    local D, _ok_22317, _condition_22318, _delta_22278, _start_22279, _init_arg_22282, _init_arg_22283, _D_bucket_22280, _ok_22292, _condition_22316, _bucket_22293, _remaining_22294, _condition_22302, _init_arg_22325, _init_arg_22326, _active_22319, _lo_22296, _hi_22297, _count_22295, _condition_22301, _D_bucket_prev_22281, _D_reached_22298, _init_arg_22336, _init_arg_22337, __active_22319_alt_22335, __active_22319_in_dense_22338, __active_22319_nnz_22341, __active_22319_use_dense_22339, __active_22319_to_sparse_22340, __active_22319_stored_22342, __active_22319_in_alt_22343, _G_L_22286, _G_H_22289, _bucket_22303, _remaining_22304, _condition_22315, _lo_22306, _hi_22307, _count_22305, _condition_22314, _init_arg_22329, _init_arg_22330, _active_22320, _D_reached_22308, _init_arg_22345, _init_arg_22346, __active_22320_alt_22344, __active_22320_in_dense_22347, __active_22320_nnz_22350, __active_22320_use_dense_22348, __active_22320_to_sparse_22349, __active_22320_stored_22351, __active_22320_in_alt_22352, __D_bucket_22280_prev_22321, _init_arg_22331, _init_arg_22332, _active_22322, _D_reached_heavy_22311, _init_arg_22327, _init_arg_22328, _init_arg_22363, _init_arg_22364, __active_22322_alt_22362, __active_22322_in_dense_22365, _init_arg_22354, _init_arg_22355, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22320_nnz_22359, __active_22320_use_dense_22357, __active_22320_to_sparse_22358, __active_22320_stored_22360, __active_22320_in_alt_22361, __active_22322_nnz_22368, __active_22322_use_dense_22366, __active_22322_to_sparse_22367, __active_22322_stored_22369, __active_22322_in_alt_22370, _changed_22398, _D_prev_22323, _init_arg_22333, _init_arg_22334, _active_22324, D_new, _init_arg_22372, _init_arg_22373, __active_22324_alt_22371, __active_22324_in_dense_22374, _changed_22389, _changed_22380, __D_prev_22323_prev_22381, __active_22324_nnz_22377, __active_22324_use_dense_22375, __active_22324_to_sparse_22376, __active_22324_stored_22378, __D_prev_22323_changed_22384, _D_changed_22388, __active_22324_in_alt_22379
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_22317 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_22318 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_22318, D, G, ) = kernel_9dd0e53db1644671be479b2c5d392fe6(S, G, D, _ok_22317, _condition_22318, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_22317 = glam_release!(_ok_22317, glam_args)
    if _condition_22318[]
        _condition_22318 = glam_release!(_condition_22318, glam_args)
        _delta_22278 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_22279 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_22282 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _init_arg_22283 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        (_delta_22278, _init_arg_22282, _init_arg_22283, _start_22279, D, G, ) = kernel_7194e7170fb34369a192a2cfefbaf72d(D, G, _delta_22278, _start_22279, _init_arg_22282, _init_arg_22283, finch_size(D, 0), finch_size(D, 1))
        _D_bucket_22280 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22282[]) * Int(_init_arg_22283[]))), Int(_init_arg_22283[])), Int(_init_arg_22282[])))
        _init_arg_22282 = glam_release!(_init_arg_22282, glam_args)
        _init_arg_22283 = glam_release!(_init_arg_22283, glam_args)
        _ok_22292 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_22316 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_22280, _condition_22316, _delta_22278, _start_22279, D, G, ) = kernel_b1f5f2a5aa4d4a12a0b77b84a8aa8a95(G, _delta_22278, _D_bucket_22280, _start_22279, D, _ok_22292, _condition_22316, finch_size(G, 0), finch_size(G, 1))
        _ok_22292 = glam_release!(_ok_22292, glam_args)
        if _condition_22316[]
            _condition_22316 = glam_release!(_condition_22316, glam_args)
            _bucket_22293 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_22294 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_22302 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_22325 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_22326 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_bucket_22293, _condition_22302, _delta_22278, _init_arg_22325, _init_arg_22326, _start_22279, D, G, ) = kernel_94eb24adad0d4be59747b09eb0e9f152(_D_bucket_22280, _delta_22278, _start_22279, D, G, _bucket_22293, _remaining_22294, _condition_22302, _init_arg_22325, _init_arg_22326)
            _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
            _remaining_22294 = glam_release!(_remaining_22294, glam_args)
            _active_22319 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22325[]) * Int(_init_arg_22326[]))), Int(_init_arg_22326[])), Int(_init_arg_22325[])))
            _init_arg_22325 = glam_release!(_init_arg_22325, glam_args)
            _init_arg_22326 = glam_release!(_init_arg_22326, glam_args)
            while _condition_22302[]
                _condition_22302 = glam_release!(_condition_22302, glam_args)
                _lo_22296 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_22297 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_22280 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_22295 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_22301 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_22280, _active_22319, _bucket_22293, _condition_22301, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, ) = kernel_e9ae44620ca042f08a1f275bd1d7fff1(_start_22279, _bucket_22293, _delta_22278, D, _active_22319, G, _lo_22296, _hi_22297, _D_bucket_22280, _count_22295, _condition_22301, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1))
                _count_22295 = glam_release!(_count_22295, glam_args)
                while _condition_22301[]
                    _condition_22301 = glam_release!(_condition_22301, glam_args)
                    _D_bucket_prev_22281 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), ))
                    _D_reached_22298 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), ))
                    _count_22295 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_22301 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_22336 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_22337 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _D_bucket_prev_22281, _D_bucket_22280 = _D_bucket_22280, _D_bucket_prev_22281
                    (_D_bucket_22280, _D_bucket_prev_22281, _active_22319, _bucket_22293, _condition_22301, _delta_22278, _hi_22297, _init_arg_22336, _init_arg_22337, _lo_22296, _start_22279, D, G, ) = kernel_13af5b68fa5d444b89f7006ff8ddd339(_D_bucket_22280, G, D, _lo_22296, _hi_22297, _active_22319, _bucket_22293, _delta_22278, _start_22279, _D_bucket_prev_22281, _D_reached_22298, _count_22295, _condition_22301, _init_arg_22336, _init_arg_22337, finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), finch_size(_D_reached_22298, 0), finch_size(_D_reached_22298, 1))
                    _D_reached_22298 = glam_release!(_D_reached_22298, glam_args)
                    _count_22295 = glam_release!(_count_22295, glam_args)
                    __active_22319_alt_22335 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22336[]) * Int(_init_arg_22337[]))), Int(_init_arg_22337[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22336[]) + 1)), zeros(Bool, Int(_init_arg_22336[]) * Int(_init_arg_22337[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22336[])))
                    _init_arg_22336 = glam_release!(_init_arg_22336, glam_args)
                    _init_arg_22337 = glam_release!(_init_arg_22337, glam_args)
                    __active_22319_in_dense_22338 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_22319_alt_22335, __active_22319_in_dense_22338, _D_bucket_22280, _D_bucket_prev_22281, _active_22319, _bucket_22293, _condition_22301, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, ) = kernel_fcb8938a71cb402497abfc4af67fe8ef(__active_22319_alt_22335, _D_bucket_22280, _D_bucket_prev_22281, _active_22319, _bucket_22293, _condition_22301, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, __active_22319_in_dense_22338)
                    while _condition_22301[]
                        _condition_22301 = glam_release!(_condition_22301, glam_args)
                        _active_22319 = glam_release!(_active_22319, glam_args)
                        _active_22319 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                        _D_reached_22298 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                        _count_22295 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_22301 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_22319_alt_22335, __active_22319_in_dense_22338, _D_bucket_22280, _D_bucket_prev_22281, _active_22319, _bucket_22293, _condition_22301, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, ) = kernel_ce19317da1724e10bf61b98872d0ad49(_D_bucket_prev_22281, _D_bucket_22280, G, D, _lo_22296, _hi_22297, __active_22319_alt_22335, __active_22319_in_dense_22338, _bucket_22293, _delta_22278, _start_22279, _active_22319, _D_reached_22298, _count_22295, _condition_22301, finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_22319, 0), finch_size(_active_22319, 1), finch_size(_D_reached_22298, 0), finch_size(_D_reached_22298, 1))
                        _D_reached_22298 = glam_release!(_D_reached_22298, glam_args)
                        _count_22295 = glam_release!(_count_22295, glam_args)
                        while _condition_22301[]
                            _condition_22301 = glam_release!(_condition_22301, glam_args)
                            if __active_22319_in_dense_22338[]
                                __active_22319_in_dense_22338 = glam_release!(__active_22319_in_dense_22338, glam_args)
                                _active_22319 = glam_release!(_active_22319, glam_args)
                                _active_22319 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                                __active_22319_nnz_22341 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_22319_use_dense_22339 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_22319_to_sparse_22340 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_22319_alt_22335, __active_22319_to_sparse_22340, __active_22319_use_dense_22339, _D_bucket_22280, _D_bucket_prev_22281, _active_22319, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, ) = kernel_f09aa9050ff24389b076f2f061bdc1a2(_D_bucket_prev_22281, _D_bucket_22280, __active_22319_alt_22335, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, _active_22319, __active_22319_nnz_22341, __active_22319_use_dense_22339, __active_22319_to_sparse_22340, finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), finch_size(_active_22319, 0), finch_size(_active_22319, 1))
                                __active_22319_nnz_22341 = glam_release!(__active_22319_nnz_22341, glam_args)
                                if __active_22319_to_sparse_22340[]
                                    __active_22319_to_sparse_22340 = glam_release!(__active_22319_to_sparse_22340, glam_args)
                                    __active_22319_alt_22335 = glam_release!(__active_22319_alt_22335, glam_args)
                                    __active_22319_alt_22335 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22319, 0), finch_size(_active_22319, 1), ))
                                    (__active_22319_alt_22335, __active_22319_use_dense_22339, _D_bucket_22280, _D_bucket_prev_22281, _active_22319, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, ) = kernel_ea7b3844ec88449483c750cca3520788(_active_22319, __active_22319_use_dense_22339, _D_bucket_22280, _D_bucket_prev_22281, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, __active_22319_alt_22335, finch_size(_active_22319, 0), finch_size(_active_22319, 1))
                                else
                                    __active_22319_to_sparse_22340 = glam_release!(__active_22319_to_sparse_22340, glam_args)
                                end
                            else
                                __active_22319_in_dense_22338 = glam_release!(__active_22319_in_dense_22338, glam_args)
                                __active_22319_alt_22335 = glam_release!(__active_22319_alt_22335, glam_args)
                                __active_22319_alt_22335 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                                (__active_22319_alt_22335, _D_bucket_22280, _D_bucket_prev_22281, _active_22319, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, ) = kernel_adb142cb4729421cb267b9a525b6a89a(_D_bucket_prev_22281, _D_bucket_22280, _active_22319, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, __active_22319_alt_22335, finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1))
                                __active_22319_stored_22342 = glam_dimension_size(__active_22319_alt_22335, 1)
                                __active_22319_use_dense_22339 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_22319_alt_22335, __active_22319_use_dense_22339, _D_bucket_22280, _D_bucket_prev_22281, _active_22319, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, ) = kernel_870843e75cfa4df982b6b06437b75397(__active_22319_stored_22342, __active_22319_alt_22335, _D_bucket_22280, _D_bucket_prev_22281, _active_22319, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, __active_22319_use_dense_22339)
                                __active_22319_stored_22342 = glam_release!(__active_22319_stored_22342, glam_args)
                                if __active_22319_use_dense_22339[]
                                    _active_22319 = glam_release!(_active_22319, glam_args)
                                    _active_22319 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22319_alt_22335, 0), finch_size(__active_22319_alt_22335, 1), ))
                                    (__active_22319_alt_22335, __active_22319_use_dense_22339, _D_bucket_22280, _D_bucket_prev_22281, _active_22319, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, ) = kernel_cb6952601b6748e287e609aa2d4f348b(__active_22319_alt_22335, __active_22319_use_dense_22339, _D_bucket_22280, _D_bucket_prev_22281, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, _active_22319, finch_size(__active_22319_alt_22335, 0), finch_size(__active_22319_alt_22335, 1))
                                end
                            end
                            __active_22319_in_dense_22338 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_22319_alt_22335, __active_22319_in_dense_22338, __active_22319_use_dense_22339, _D_bucket_22280, _D_bucket_prev_22281, _active_22319, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, ) = kernel_8d40b5b946424721b9366bc79520946e(__active_22319_use_dense_22339, __active_22319_alt_22335, _D_bucket_22280, _D_bucket_prev_22281, _active_22319, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, __active_22319_in_dense_22338)
                            if __active_22319_use_dense_22339[]
                                __active_22319_use_dense_22339 = glam_release!(__active_22319_use_dense_22339, glam_args)
                                _D_reached_22298 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22319, 0), finch_size(G, 1), ))
                                (__active_22319_alt_22335, __active_22319_in_dense_22338, _D_bucket_prev_22281, _D_reached_22298, _active_22319, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, ) = kernel_9a4eaaec3abb404d8fa4ea19c0fdb044(_active_22319, _D_bucket_22280, _D_bucket_prev_22281, G, __active_22319_alt_22335, __active_22319_in_dense_22338, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, _D_reached_22298, finch_size(_active_22319, 0), finch_size(_active_22319, 1), finch_size(G, 1))
                                _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                            else
                                __active_22319_use_dense_22339 = glam_release!(__active_22319_use_dense_22339, glam_args)
                                _D_reached_22298 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_22319_alt_22335, 0), finch_size(G, 1), ))
                                (__active_22319_alt_22335, __active_22319_in_dense_22338, _D_bucket_prev_22281, _D_reached_22298, _active_22319, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, ) = kernel_1d91981d4731471c98f1c62c45104849(__active_22319_alt_22335, _D_bucket_22280, _D_bucket_prev_22281, G, __active_22319_in_dense_22338, _active_22319, _bucket_22293, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, _D_reached_22298, finch_size(__active_22319_alt_22335, 0), finch_size(__active_22319_alt_22335, 1), finch_size(G, 1))
                                _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                            end
                            _D_bucket_22280 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_22295 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_22301 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_22319_alt_22335, __active_22319_in_dense_22338, _D_bucket_22280, _D_bucket_prev_22281, _active_22319, _bucket_22293, _condition_22301, _delta_22278, _hi_22297, _lo_22296, _start_22279, D, G, ) = kernel_c9aab8de275b4bc797cda3beb4161161(D, _D_reached_22298, _lo_22296, _hi_22297, _D_bucket_prev_22281, __active_22319_alt_22335, __active_22319_in_dense_22338, _active_22319, _bucket_22293, _delta_22278, _start_22279, G, _D_bucket_22280, _count_22295, _condition_22301, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_22298, 0), finch_size(_D_reached_22298, 1), finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1))
                            _D_reached_22298 = glam_release!(_D_reached_22298, glam_args)
                            _count_22295 = glam_release!(_count_22295, glam_args)
                        end
                        _condition_22301 = glam_release!(_condition_22301, glam_args)
                        break
                    end
                    _condition_22301 = glam_release!(_condition_22301, glam_args)
                    __active_22319_in_alt_22343 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_22319_alt_22335, __active_22319_in_alt_22343, _active_22319, _bucket_22293, _delta_22278, _start_22279, D, G, ) = kernel_80917129e8b348dd8387fc8efa93f5d8(__active_22319_in_dense_22338, __active_22319_alt_22335, _active_22319, _bucket_22293, _delta_22278, _start_22279, D, G, __active_22319_in_alt_22343)
                    __active_22319_in_dense_22338 = glam_release!(__active_22319_in_dense_22338, glam_args)
                    _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                    _D_bucket_prev_22281 = glam_release!(_D_bucket_prev_22281, glam_args)
                    _hi_22297 = glam_release!(_hi_22297, glam_args)
                    _lo_22296 = glam_release!(_lo_22296, glam_args)
                    if __active_22319_in_alt_22343[]
                        __active_22319_in_alt_22343 = glam_release!(__active_22319_in_alt_22343, glam_args)
                        _active_22319 = glam_release!(_active_22319, glam_args)
                        _active_22319 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22319_alt_22335, 0), finch_size(__active_22319_alt_22335, 1), ))
                        (_active_22319, _bucket_22293, _delta_22278, _start_22279, D, G, ) = kernel_8f7474edf8bc415e99a8825ad9f61654(__active_22319_alt_22335, _bucket_22293, _delta_22278, _start_22279, D, G, _active_22319, finch_size(__active_22319_alt_22335, 0), finch_size(__active_22319_alt_22335, 1))
                        __active_22319_alt_22335 = glam_release!(__active_22319_alt_22335, glam_args)
                    else
                        __active_22319_in_alt_22343 = glam_release!(__active_22319_in_alt_22343, glam_args)
                        __active_22319_alt_22335 = glam_release!(__active_22319_alt_22335, glam_args)
                    end
                    break
                end
                _condition_22301 = glam_release!(_condition_22301, glam_args)
                _remaining_22294 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_22302 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_active_22319, _bucket_22293, _condition_22302, _delta_22278, _start_22279, D, G, ) = kernel_ef3c80512f8f4c64af0f57bcf73f4c6a(_bucket_22293, D, _start_22279, _delta_22278, _active_22319, G, _remaining_22294, _condition_22302, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                _hi_22297 = glam_release!(_hi_22297, glam_args)
                _lo_22296 = glam_release!(_lo_22296, glam_args)
                _remaining_22294 = glam_release!(_remaining_22294, glam_args)
            end
            _condition_22302 = glam_release!(_condition_22302, glam_args)
            _active_22319 = glam_release!(_active_22319, glam_args)
            _bucket_22293 = glam_release!(_bucket_22293, glam_args)
            _delta_22278 = glam_release!(_delta_22278, glam_args)
            _start_22279 = glam_release!(_start_22279, glam_args)
        else
            _condition_22316 = glam_release!(_condition_22316, glam_args)
            _G_L_22286 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_22289 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_22303 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_22304 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_22315 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_22289, _G_L_22286, _bucket_22303, _condition_22315, _delta_22278, _start_22279, D, ) = kernel_e4f371ad854b43829eb72752decef7e2(_delta_22278, G, _start_22279, D, _G_L_22286, _G_H_22289, _bucket_22303, _remaining_22304, _condition_22315, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
            _remaining_22304 = glam_release!(_remaining_22304, glam_args)
            while _condition_22315[]
                _condition_22315 = glam_release!(_condition_22315, glam_args)
                _lo_22306 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_22307 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_22280 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_22305 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_22314 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_22280, _G_H_22289, _G_L_22286, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_baf492ffa1ce452c9869982ac559197c(_start_22279, _bucket_22303, _delta_22278, D, _G_H_22289, _G_L_22286, _lo_22306, _hi_22307, _D_bucket_22280, _count_22305, _condition_22314, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1))
                _count_22305 = glam_release!(_count_22305, glam_args)
                while _condition_22314[]
                    _condition_22314 = glam_release!(_condition_22314, glam_args)
                    _D_bucket_prev_22281 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), ))
                    _init_arg_22329 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_22330 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _bucket_22303, _delta_22278, _hi_22307, _init_arg_22329, _init_arg_22330, _lo_22306, _start_22279, D, ) = kernel_fcc384ba0c5b4946b580602b974de851(_D_bucket_22280, _G_H_22289, _G_L_22286, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _D_bucket_prev_22281, _init_arg_22329, _init_arg_22330, finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1))
                    _active_22320 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22329[]) * Int(_init_arg_22330[]))), Int(_init_arg_22330[])), Int(_init_arg_22329[])))
                    _init_arg_22329 = glam_release!(_init_arg_22329, glam_args)
                    _init_arg_22330 = glam_release!(_init_arg_22330, glam_args)
                    _D_reached_22308 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), ))
                    _count_22305 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_22314 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_22345 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_22346 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _init_arg_22345, _init_arg_22346, _lo_22306, _start_22279, D, ) = kernel_ba41bc7f93004b81a79de1ce724e882e(_D_bucket_22280, _G_L_22286, D, _lo_22306, _hi_22307, _D_bucket_prev_22281, _active_22320, _G_H_22289, _bucket_22303, _delta_22278, _start_22279, _D_reached_22308, _count_22305, _condition_22314, _init_arg_22345, _init_arg_22346, finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), finch_size(_G_L_22286, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_22308, 0), finch_size(_D_reached_22308, 1))
                    _D_reached_22308 = glam_release!(_D_reached_22308, glam_args)
                    _active_22320 = glam_release!(_active_22320, glam_args)
                    _count_22305 = glam_release!(_count_22305, glam_args)
                    __active_22320_alt_22344 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22345[]) * Int(_init_arg_22346[]))), Int(_init_arg_22346[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22345[]) + 1)), zeros(Bool, Int(_init_arg_22345[]) * Int(_init_arg_22346[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22345[])))
                    _init_arg_22345 = glam_release!(_init_arg_22345, glam_args)
                    _init_arg_22346 = glam_release!(_init_arg_22346, glam_args)
                    __active_22320_in_dense_22347 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_22320_alt_22344, __active_22320_in_dense_22347, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_464c459dafef4c2ba20f0491cc1cee2b(__active_22320_alt_22344, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_in_dense_22347)
                    while _condition_22314[]
                        _condition_22314 = glam_release!(_condition_22314, glam_args)
                        _active_22320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                        _D_reached_22308 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                        _count_22305 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_22314 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_22320_alt_22344, __active_22320_in_dense_22347, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_3d65de5448e2478a89a8aa7eb641075b(_D_bucket_prev_22281, _D_bucket_22280, _G_L_22286, D, _lo_22306, _hi_22307, __active_22320_alt_22344, __active_22320_in_dense_22347, _G_H_22289, _bucket_22303, _delta_22278, _start_22279, _active_22320, _D_reached_22308, _count_22305, _condition_22314, finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), finch_size(_G_L_22286, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_22320, 0), finch_size(_active_22320, 1), finch_size(_D_reached_22308, 0), finch_size(_D_reached_22308, 1))
                        _D_reached_22308 = glam_release!(_D_reached_22308, glam_args)
                        _count_22305 = glam_release!(_count_22305, glam_args)
                        while _condition_22314[]
                            _condition_22314 = glam_release!(_condition_22314, glam_args)
                            if __active_22320_in_dense_22347[]
                                __active_22320_in_dense_22347 = glam_release!(__active_22320_in_dense_22347, glam_args)
                                _active_22320 = glam_release!(_active_22320, glam_args)
                                _active_22320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                                __active_22320_nnz_22350 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_22320_use_dense_22348 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_22320_to_sparse_22349 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_22320_alt_22344, __active_22320_to_sparse_22349, __active_22320_use_dense_22348, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_9becc2d11b3f4979a49767912135c6da(_D_bucket_prev_22281, _D_bucket_22280, __active_22320_alt_22344, _G_H_22289, _G_L_22286, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _active_22320, __active_22320_nnz_22350, __active_22320_use_dense_22348, __active_22320_to_sparse_22349, finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), finch_size(_active_22320, 0), finch_size(_active_22320, 1))
                                __active_22320_nnz_22350 = glam_release!(__active_22320_nnz_22350, glam_args)
                                if __active_22320_to_sparse_22349[]
                                    __active_22320_to_sparse_22349 = glam_release!(__active_22320_to_sparse_22349, glam_args)
                                    __active_22320_alt_22344 = glam_release!(__active_22320_alt_22344, glam_args)
                                    __active_22320_alt_22344 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22320, 0), finch_size(_active_22320, 1), ))
                                    (__active_22320_alt_22344, __active_22320_use_dense_22348, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_70dde524aafe4f74afa5f48d7c2997f6(_active_22320, __active_22320_use_dense_22348, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_alt_22344, finch_size(_active_22320, 0), finch_size(_active_22320, 1))
                                else
                                    __active_22320_to_sparse_22349 = glam_release!(__active_22320_to_sparse_22349, glam_args)
                                end
                            else
                                __active_22320_in_dense_22347 = glam_release!(__active_22320_in_dense_22347, glam_args)
                                __active_22320_alt_22344 = glam_release!(__active_22320_alt_22344, glam_args)
                                __active_22320_alt_22344 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                                (__active_22320_alt_22344, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_9c3fe475560c48e6a58e52519e7f3752(_D_bucket_prev_22281, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_alt_22344, finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1))
                                __active_22320_stored_22351 = glam_dimension_size(__active_22320_alt_22344, 1)
                                __active_22320_use_dense_22348 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_22320_alt_22344, __active_22320_use_dense_22348, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_c5af143c7b314d6db804c6cfc360dddc(__active_22320_stored_22351, __active_22320_alt_22344, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_use_dense_22348)
                                __active_22320_stored_22351 = glam_release!(__active_22320_stored_22351, glam_args)
                                if __active_22320_use_dense_22348[]
                                    _active_22320 = glam_release!(_active_22320, glam_args)
                                    _active_22320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22320_alt_22344, 0), finch_size(__active_22320_alt_22344, 1), ))
                                    (__active_22320_alt_22344, __active_22320_use_dense_22348, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_91f7421b1acd4f459c73de1616d0f0bb(__active_22320_alt_22344, __active_22320_use_dense_22348, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _active_22320, finch_size(__active_22320_alt_22344, 0), finch_size(__active_22320_alt_22344, 1))
                                end
                            end
                            __active_22320_in_dense_22347 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_22320_alt_22344, __active_22320_in_dense_22347, __active_22320_use_dense_22348, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_d48877e66f5c4c128fb19c15d73ec732(__active_22320_use_dense_22348, __active_22320_alt_22344, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_in_dense_22347)
                            if __active_22320_use_dense_22348[]
                                __active_22320_use_dense_22348 = glam_release!(__active_22320_use_dense_22348, glam_args)
                                _D_reached_22308 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22320, 0), finch_size(_G_L_22286, 1), ))
                                (__active_22320_alt_22344, __active_22320_in_dense_22347, _D_bucket_prev_22281, _D_reached_22308, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_0f574485dfca44d293ae91cb27084a23(_active_22320, _D_bucket_22280, _D_bucket_prev_22281, _G_L_22286, __active_22320_alt_22344, __active_22320_in_dense_22347, _G_H_22289, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _D_reached_22308, finch_size(_active_22320, 0), finch_size(_active_22320, 1), finch_size(_G_L_22286, 1))
                                _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                            else
                                __active_22320_use_dense_22348 = glam_release!(__active_22320_use_dense_22348, glam_args)
                                _D_reached_22308 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_22320_alt_22344, 0), finch_size(_G_L_22286, 1), ))
                                (__active_22320_alt_22344, __active_22320_in_dense_22347, _D_bucket_prev_22281, _D_reached_22308, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_ffd5bb245e244ffd84561d34a6ba1386(__active_22320_alt_22344, _D_bucket_22280, _D_bucket_prev_22281, _G_L_22286, __active_22320_in_dense_22347, _G_H_22289, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _D_reached_22308, finch_size(__active_22320_alt_22344, 0), finch_size(__active_22320_alt_22344, 1), finch_size(_G_L_22286, 1))
                                _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                            end
                            _D_bucket_22280 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_22305 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_22314 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_22320_alt_22344, __active_22320_in_dense_22347, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_97fd7d19cc29485293adfeba7e236673(D, _D_reached_22308, _lo_22306, _hi_22307, _D_bucket_prev_22281, __active_22320_alt_22344, __active_22320_in_dense_22347, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _start_22279, _D_bucket_22280, _count_22305, _condition_22314, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_22308, 0), finch_size(_D_reached_22308, 1), finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1))
                            _D_reached_22308 = glam_release!(_D_reached_22308, glam_args)
                            _count_22305 = glam_release!(_count_22305, glam_args)
                        end
                        _condition_22314 = glam_release!(_condition_22314, glam_args)
                        break
                    end
                    _condition_22314 = glam_release!(_condition_22314, glam_args)
                    __active_22320_in_alt_22352 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_22320_in_alt_22352, _G_H_22289, _G_L_22286, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_c00a324a891b48fbaed95dafb1ccd43f(__active_22320_in_dense_22347, _G_H_22289, _G_L_22286, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_in_alt_22352)
                    __active_22320_alt_22344 = glam_release!(__active_22320_alt_22344, glam_args)
                    __active_22320_in_dense_22347 = glam_release!(__active_22320_in_dense_22347, glam_args)
                    _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                    _D_bucket_prev_22281 = glam_release!(_D_bucket_prev_22281, glam_args)
                    _active_22320 = glam_release!(_active_22320, glam_args)
                    if __active_22320_in_alt_22352[]
                        __active_22320_in_alt_22352 = glam_release!(__active_22320_in_alt_22352, glam_args)
                    else
                        __active_22320_in_alt_22352 = glam_release!(__active_22320_in_alt_22352, glam_args)
                    end
                    break
                end
                _condition_22314 = glam_release!(_condition_22314, glam_args)
                _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                _D_bucket_22280 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_22280_prev_22321 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _init_arg_22331 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_22332 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_22280_prev_22321, _D_bucket_22280, _G_H_22289, _G_L_22286, _bucket_22303, _delta_22278, _init_arg_22331, _init_arg_22332, _start_22279, D, ) = kernel_25796bb85b744d55affc767b72ee7e81(D, _lo_22306, _hi_22307, _G_H_22289, _G_L_22286, _bucket_22303, _delta_22278, _start_22279, _D_bucket_22280, __D_bucket_22280_prev_22321, _init_arg_22331, _init_arg_22332, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1))
                _hi_22307 = glam_release!(_hi_22307, glam_args)
                _lo_22306 = glam_release!(_lo_22306, glam_args)
                _active_22322 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22331[]) * Int(_init_arg_22332[]))), Int(_init_arg_22332[])), Int(_init_arg_22331[])))
                _init_arg_22331 = glam_release!(_init_arg_22331, glam_args)
                _init_arg_22332 = glam_release!(_init_arg_22332, glam_args)
                _D_reached_heavy_22311 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_22280, 0), finch_size(_G_H_22289, 1), ))
                _remaining_22304 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_22315 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_22327 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_22328 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_22280_prev_22321, _G_H_22289, _G_L_22286, _active_22322, _bucket_22303, _condition_22315, _delta_22278, _init_arg_22327, _init_arg_22328, _start_22279, D, ) = kernel_8a04336d818d48b58883fba9f68915a5(_D_bucket_22280, _G_H_22289, D, _bucket_22303, _start_22279, _delta_22278, __D_bucket_22280_prev_22321, _G_L_22286, _active_22322, _D_reached_heavy_22311, _remaining_22304, _condition_22315, _init_arg_22327, _init_arg_22328, finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), finch_size(_G_H_22289, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_22311, 0), finch_size(_D_reached_heavy_22311, 1))
                _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                _D_reached_heavy_22311 = glam_release!(_D_reached_heavy_22311, glam_args)
                _remaining_22304 = glam_release!(_remaining_22304, glam_args)
                _active_22320 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22327[]) * Int(_init_arg_22328[]))), Int(_init_arg_22328[])), Int(_init_arg_22327[])))
                _init_arg_22327 = glam_release!(_init_arg_22327, glam_args)
                _init_arg_22328 = glam_release!(_init_arg_22328, glam_args)
                _init_arg_22363 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_22364 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_22280_prev_22321, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _condition_22315, _delta_22278, _init_arg_22363, _init_arg_22364, _start_22279, D, ) = kernel_3dfe43d725c64da9ab6f74c0a5dbe794(_active_22322, __D_bucket_22280_prev_22321, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _condition_22315, _delta_22278, _start_22279, D, _init_arg_22363, _init_arg_22364)
                _active_22322 = glam_release!(_active_22322, glam_args)
                __active_22322_alt_22362 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22363[]) * Int(_init_arg_22364[]))), Int(_init_arg_22364[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22363[]) + 1)), zeros(Bool, Int(_init_arg_22363[]) * Int(_init_arg_22364[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22363[])))
                _init_arg_22363 = glam_release!(_init_arg_22363, glam_args)
                _init_arg_22364 = glam_release!(_init_arg_22364, glam_args)
                __active_22322_in_dense_22365 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _condition_22315, _delta_22278, _start_22279, D, ) = kernel_d5beaf7b46bc41cd999f9a9f6d90dd12(__D_bucket_22280_prev_22321, __active_22322_alt_22362, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _condition_22315, _delta_22278, _start_22279, D, __active_22322_in_dense_22365)
                while _condition_22315[]
                    _condition_22315 = glam_release!(_condition_22315, glam_args)
                    _lo_22306 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_22307 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_22280 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_22305 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_22314 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_201e75c13e544555bb6f638897c7333b(_start_22279, _bucket_22303, _delta_22278, D, __D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _lo_22306, _hi_22307, _D_bucket_22280, _count_22305, _condition_22314, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1))
                    _count_22305 = glam_release!(_count_22305, glam_args)
                    while _condition_22314[]
                        _condition_22314 = glam_release!(_condition_22314, glam_args)
                        _D_bucket_prev_22281 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), ))
                        _D_reached_22308 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), ))
                        _count_22305 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_22314 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_22354 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _init_arg_22355 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _D_bucket_prev_22281, _D_bucket_22280 = _D_bucket_22280, _D_bucket_prev_22281
                        (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _init_arg_22354, _init_arg_22355, _lo_22306, _start_22279, D, ) = kernel_193d2c32c9ec49ec89267743ff3f1f3c(_D_bucket_22280, _G_L_22286, D, _lo_22306, _hi_22307, _active_22320, __D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _bucket_22303, _delta_22278, _start_22279, _D_bucket_prev_22281, _D_reached_22308, _count_22305, _condition_22314, _init_arg_22354, _init_arg_22355, finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), finch_size(_G_L_22286, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), finch_size(_D_reached_22308, 0), finch_size(_D_reached_22308, 1))
                        _D_reached_22308 = glam_release!(_D_reached_22308, glam_args)
                        _count_22305 = glam_release!(_count_22305, glam_args)
                        __active_22320_alt_22353 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22354[]) * Int(_init_arg_22355[]))), Int(_init_arg_22355[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22354[]) + 1)), zeros(Bool, Int(_init_arg_22354[]) * Int(_init_arg_22355[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22354[])))
                        _init_arg_22354 = glam_release!(_init_arg_22354, glam_args)
                        _init_arg_22355 = glam_release!(_init_arg_22355, glam_args)
                        __active_22320_in_dense_22356 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_63f6701637d148a5857484e9e8a61d83(__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_in_dense_22356)
                        while _condition_22314[]
                            _condition_22314 = glam_release!(_condition_22314, glam_args)
                            _active_22320 = glam_release!(_active_22320, glam_args)
                            _active_22320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                            _D_reached_22308 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                            _count_22305 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_22314 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_54a45634cff94416b364f13918259d55(_D_bucket_prev_22281, _D_bucket_22280, _G_L_22286, D, _lo_22306, _hi_22307, __D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _bucket_22303, _delta_22278, _start_22279, _active_22320, _D_reached_22308, _count_22305, _condition_22314, finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), finch_size(_G_L_22286, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_22320, 0), finch_size(_active_22320, 1), finch_size(_D_reached_22308, 0), finch_size(_D_reached_22308, 1))
                            _D_reached_22308 = glam_release!(_D_reached_22308, glam_args)
                            _count_22305 = glam_release!(_count_22305, glam_args)
                            while _condition_22314[]
                                _condition_22314 = glam_release!(_condition_22314, glam_args)
                                if __active_22320_in_dense_22356[]
                                    __active_22320_in_dense_22356 = glam_release!(__active_22320_in_dense_22356, glam_args)
                                    _active_22320 = glam_release!(_active_22320, glam_args)
                                    _active_22320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                                    __active_22320_nnz_22359 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    __active_22320_use_dense_22357 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_22320_to_sparse_22358 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_to_sparse_22358, __active_22320_use_dense_22357, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_0a7e6cefd4e7479fae0ed1dcbbf52184(_D_bucket_prev_22281, _D_bucket_22280, __D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _active_22320, __active_22320_nnz_22359, __active_22320_use_dense_22357, __active_22320_to_sparse_22358, finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), finch_size(_active_22320, 0), finch_size(_active_22320, 1))
                                    __active_22320_nnz_22359 = glam_release!(__active_22320_nnz_22359, glam_args)
                                    if __active_22320_to_sparse_22358[]
                                        __active_22320_to_sparse_22358 = glam_release!(__active_22320_to_sparse_22358, glam_args)
                                        __active_22320_alt_22353 = glam_release!(__active_22320_alt_22353, glam_args)
                                        __active_22320_alt_22353 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22320, 0), finch_size(_active_22320, 1), ))
                                        (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_use_dense_22357, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_55a94646d76b4718b9fffea7983c9467(_active_22320, __D_bucket_22280_prev_22321, __active_22320_use_dense_22357, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_alt_22353, finch_size(_active_22320, 0), finch_size(_active_22320, 1))
                                    else
                                        __active_22320_to_sparse_22358 = glam_release!(__active_22320_to_sparse_22358, glam_args)
                                    end
                                else
                                    __active_22320_in_dense_22356 = glam_release!(__active_22320_in_dense_22356, glam_args)
                                    __active_22320_alt_22353 = glam_release!(__active_22320_alt_22353, glam_args)
                                    __active_22320_alt_22353 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                                    (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_757dd2bbcdd3422dab8f21a2b5d5d3ab(_D_bucket_prev_22281, _D_bucket_22280, __D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_alt_22353, finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1))
                                    __active_22320_stored_22360 = glam_dimension_size(__active_22320_alt_22353, 1)
                                    __active_22320_use_dense_22357 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_use_dense_22357, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_6dc69114b1bd4d4a92003218585d05c5(__active_22320_stored_22360, __active_22320_alt_22353, __D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_use_dense_22357)
                                    __active_22320_stored_22360 = glam_release!(__active_22320_stored_22360, glam_args)
                                    if __active_22320_use_dense_22357[]
                                        _active_22320 = glam_release!(_active_22320, glam_args)
                                        _active_22320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22320_alt_22353, 0), finch_size(__active_22320_alt_22353, 1), ))
                                        (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_use_dense_22357, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_3daba7b0ed1141a7b047edb942c13f08(__active_22320_alt_22353, __D_bucket_22280_prev_22321, __active_22320_use_dense_22357, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _active_22320, finch_size(__active_22320_alt_22353, 0), finch_size(__active_22320_alt_22353, 1))
                                    end
                                end
                                __active_22320_in_dense_22356 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22320_use_dense_22357, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_8dd13cc98892482788cad1c159e580f1(__active_22320_use_dense_22357, __D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_in_dense_22356)
                                if __active_22320_use_dense_22357[]
                                    __active_22320_use_dense_22357 = glam_release!(__active_22320_use_dense_22357, glam_args)
                                    _D_reached_22308 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22320, 0), finch_size(_G_L_22286, 1), ))
                                    (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_prev_22281, _D_reached_22308, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_8c26e38d8a8a4d5b893c81170d6a4ff4(_active_22320, _D_bucket_22280, _D_bucket_prev_22281, _G_L_22286, __D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _D_reached_22308, finch_size(_active_22320, 0), finch_size(_active_22320, 1), finch_size(_G_L_22286, 1))
                                    _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                                else
                                    __active_22320_use_dense_22357 = glam_release!(__active_22320_use_dense_22357, glam_args)
                                    _D_reached_22308 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_22320_alt_22353, 0), finch_size(_G_L_22286, 1), ))
                                    (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_prev_22281, _D_reached_22308, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_a9701ecf6fa249db927fd40951d28570(__active_22320_alt_22353, _D_bucket_22280, _D_bucket_prev_22281, _G_L_22286, __D_bucket_22280_prev_22321, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _D_reached_22308, finch_size(__active_22320_alt_22353, 0), finch_size(__active_22320_alt_22353, 1), finch_size(_G_L_22286, 1))
                                    _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                                end
                                _D_bucket_22280 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                _count_22305 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_22314 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_43207215461e4fdfa52b98221d338e77(D, _D_reached_22308, _lo_22306, _hi_22307, _D_bucket_prev_22281, __D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _start_22279, _D_bucket_22280, _count_22305, _condition_22314, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_22308, 0), finch_size(_D_reached_22308, 1), finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1))
                                _D_reached_22308 = glam_release!(_D_reached_22308, glam_args)
                                _count_22305 = glam_release!(_count_22305, glam_args)
                            end
                            _condition_22314 = glam_release!(_condition_22314, glam_args)
                            break
                        end
                        _condition_22314 = glam_release!(_condition_22314, glam_args)
                        __active_22320_in_alt_22361 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_alt_22361, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_1524287ccc3a4f62b25989fb685e444a(__active_22320_in_dense_22356, __D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_in_alt_22361)
                        __active_22320_in_dense_22356 = glam_release!(__active_22320_in_dense_22356, glam_args)
                        _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                        _D_bucket_prev_22281 = glam_release!(_D_bucket_prev_22281, glam_args)
                        if __active_22320_in_alt_22361[]
                            __active_22320_in_alt_22361 = glam_release!(__active_22320_in_alt_22361, glam_args)
                            _active_22320 = glam_release!(_active_22320, glam_args)
                            _active_22320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22320_alt_22353, 0), finch_size(__active_22320_alt_22353, 1), ))
                            (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_66323f6a26554800be462a1d29d63be8(__active_22320_alt_22353, __D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _active_22320, finch_size(__active_22320_alt_22353, 0), finch_size(__active_22320_alt_22353, 1))
                            __active_22320_alt_22353 = glam_release!(__active_22320_alt_22353, glam_args)
                        else
                            __active_22320_in_alt_22361 = glam_release!(__active_22320_in_alt_22361, glam_args)
                            __active_22320_alt_22353 = glam_release!(__active_22320_alt_22353, glam_args)
                        end
                        break
                    end
                    _condition_22314 = glam_release!(_condition_22314, glam_args)
                    _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                    _D_bucket_22280 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_22322 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_heavy_22311 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _remaining_22304 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_22315 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _condition_22315, _delta_22278, _start_22279, D, ) = kernel_3b9d1d8502444c5eaadf94b9e047bdbe(D, _lo_22306, _hi_22307, __D_bucket_22280_prev_22321, _G_H_22289, _bucket_22303, _start_22279, _delta_22278, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_L_22286, _active_22320, _D_bucket_22280, _active_22322, _D_reached_heavy_22311, _remaining_22304, _condition_22315, finch_size(D, 0), finch_size(D, 1), finch_size(__D_bucket_22280_prev_22321, 0), finch_size(__D_bucket_22280_prev_22321, 1), finch_size(_G_H_22289, 1), finch_size(_active_22322, 0), finch_size(_active_22322, 1), finch_size(_D_reached_heavy_22311, 0), finch_size(_D_reached_heavy_22311, 1))
                    _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                    _D_reached_heavy_22311 = glam_release!(_D_reached_heavy_22311, glam_args)
                    _hi_22307 = glam_release!(_hi_22307, glam_args)
                    _lo_22306 = glam_release!(_lo_22306, glam_args)
                    _remaining_22304 = glam_release!(_remaining_22304, glam_args)
                    while _condition_22315[]
                        _condition_22315 = glam_release!(_condition_22315, glam_args)
                        _lo_22306 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_22307 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_22280 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _count_22305 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_22314 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_aad77d98690d47ccb5dcdfb26a04558b(_start_22279, _bucket_22303, _delta_22278, D, __D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _lo_22306, _hi_22307, _D_bucket_22280, _count_22305, _condition_22314, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1))
                        _count_22305 = glam_release!(_count_22305, glam_args)
                        while _condition_22314[]
                            _condition_22314 = glam_release!(_condition_22314, glam_args)
                            _D_bucket_prev_22281 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), ))
                            _D_reached_22308 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), ))
                            _count_22305 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_22314 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_22354 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _init_arg_22355 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _D_bucket_prev_22281, _D_bucket_22280 = _D_bucket_22280, _D_bucket_prev_22281
                            (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _init_arg_22354, _init_arg_22355, _lo_22306, _start_22279, D, ) = kernel_cb302dc2acfc49138fc3f44894e15c3e(_D_bucket_22280, _G_L_22286, D, _lo_22306, _hi_22307, _active_22320, __D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _active_22322, _bucket_22303, _delta_22278, _start_22279, _D_bucket_prev_22281, _D_reached_22308, _count_22305, _condition_22314, _init_arg_22354, _init_arg_22355, finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), finch_size(_G_L_22286, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), finch_size(_D_reached_22308, 0), finch_size(_D_reached_22308, 1))
                            _D_reached_22308 = glam_release!(_D_reached_22308, glam_args)
                            _count_22305 = glam_release!(_count_22305, glam_args)
                            __active_22320_alt_22353 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22354[]) * Int(_init_arg_22355[]))), Int(_init_arg_22355[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22354[]) + 1)), zeros(Bool, Int(_init_arg_22354[]) * Int(_init_arg_22355[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22354[])))
                            _init_arg_22354 = glam_release!(_init_arg_22354, glam_args)
                            _init_arg_22355 = glam_release!(_init_arg_22355, glam_args)
                            __active_22320_in_dense_22356 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_c8823fa1596645d691f7ac19944a8e5a(__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_in_dense_22356)
                            while _condition_22314[]
                                _condition_22314 = glam_release!(_condition_22314, glam_args)
                                _active_22320 = glam_release!(_active_22320, glam_args)
                                _active_22320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                                _D_reached_22308 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                                _count_22305 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_22314 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_33195c7add1f40b29a1ec2e5777fcaae(_D_bucket_prev_22281, _D_bucket_22280, _G_L_22286, D, _lo_22306, _hi_22307, __D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _active_22322, _bucket_22303, _delta_22278, _start_22279, _active_22320, _D_reached_22308, _count_22305, _condition_22314, finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1), finch_size(_G_L_22286, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_22320, 0), finch_size(_active_22320, 1), finch_size(_D_reached_22308, 0), finch_size(_D_reached_22308, 1))
                                _D_reached_22308 = glam_release!(_D_reached_22308, glam_args)
                                _count_22305 = glam_release!(_count_22305, glam_args)
                                while _condition_22314[]
                                    _condition_22314 = glam_release!(_condition_22314, glam_args)
                                    if __active_22320_in_dense_22356[]
                                        __active_22320_in_dense_22356 = glam_release!(__active_22320_in_dense_22356, glam_args)
                                        _active_22320 = glam_release!(_active_22320, glam_args)
                                        _active_22320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                                        __active_22320_nnz_22359 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                        __active_22320_use_dense_22357 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_22320_to_sparse_22358 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_to_sparse_22358, __active_22320_use_dense_22357, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_750a2022ba234da090634e8deecc4cef(_D_bucket_prev_22281, _D_bucket_22280, __D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _active_22320, __active_22320_nnz_22359, __active_22320_use_dense_22357, __active_22320_to_sparse_22358, finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), finch_size(_active_22320, 0), finch_size(_active_22320, 1))
                                        __active_22320_nnz_22359 = glam_release!(__active_22320_nnz_22359, glam_args)
                                        if __active_22320_to_sparse_22358[]
                                            __active_22320_to_sparse_22358 = glam_release!(__active_22320_to_sparse_22358, glam_args)
                                            __active_22320_alt_22353 = glam_release!(__active_22320_alt_22353, glam_args)
                                            __active_22320_alt_22353 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22320, 0), finch_size(_active_22320, 1), ))
                                            (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_use_dense_22357, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_6cff15deebfa4bb9973a1e1f302d3444(_active_22320, __D_bucket_22280_prev_22321, __active_22320_use_dense_22357, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_alt_22353, finch_size(_active_22320, 0), finch_size(_active_22320, 1))
                                        else
                                            __active_22320_to_sparse_22358 = glam_release!(__active_22320_to_sparse_22358, glam_args)
                                        end
                                    else
                                        __active_22320_in_dense_22356 = glam_release!(__active_22320_in_dense_22356, glam_args)
                                        __active_22320_alt_22353 = glam_release!(__active_22320_alt_22353, glam_args)
                                        __active_22320_alt_22353 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1), ))
                                        (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_d858287f23a74e3a9a3ad3fcec414a14(_D_bucket_prev_22281, _D_bucket_22280, __D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_alt_22353, finch_size(_D_bucket_prev_22281, 0), finch_size(_D_bucket_prev_22281, 1))
                                        __active_22320_stored_22360 = glam_dimension_size(__active_22320_alt_22353, 1)
                                        __active_22320_use_dense_22357 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_use_dense_22357, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_10784377744a4c06b521fbfe209a247d(__active_22320_stored_22360, __active_22320_alt_22353, __D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_use_dense_22357)
                                        __active_22320_stored_22360 = glam_release!(__active_22320_stored_22360, glam_args)
                                        if __active_22320_use_dense_22357[]
                                            _active_22320 = glam_release!(_active_22320, glam_args)
                                            _active_22320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22320_alt_22353, 0), finch_size(__active_22320_alt_22353, 1), ))
                                            (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_use_dense_22357, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_19e3d72f7f0d4a5987ef05bd952aadf9(__active_22320_alt_22353, __D_bucket_22280_prev_22321, __active_22320_use_dense_22357, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _active_22320, finch_size(__active_22320_alt_22353, 0), finch_size(__active_22320_alt_22353, 1))
                                        end
                                    end
                                    __active_22320_in_dense_22356 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22320_use_dense_22357, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_36ea989ef30e46ad899e988db2e8e145(__active_22320_use_dense_22357, __D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_in_dense_22356)
                                    if __active_22320_use_dense_22357[]
                                        __active_22320_use_dense_22357 = glam_release!(__active_22320_use_dense_22357, glam_args)
                                        _D_reached_22308 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22320, 0), finch_size(_G_L_22286, 1), ))
                                        (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_prev_22281, _D_reached_22308, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_7bcf83fe105b4503b282f9abc7c72edb(_active_22320, _D_bucket_22280, _D_bucket_prev_22281, _G_L_22286, __D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _D_reached_22308, finch_size(_active_22320, 0), finch_size(_active_22320, 1), finch_size(_G_L_22286, 1))
                                        _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                                    else
                                        __active_22320_use_dense_22357 = glam_release!(__active_22320_use_dense_22357, glam_args)
                                        _D_reached_22308 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_22320_alt_22353, 0), finch_size(_G_L_22286, 1), ))
                                        (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_prev_22281, _D_reached_22308, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_31b99304a83d449b877e4c23a15a6ec1(__active_22320_alt_22353, _D_bucket_22280, _D_bucket_prev_22281, _G_L_22286, __D_bucket_22280_prev_22321, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _D_reached_22308, finch_size(__active_22320_alt_22353, 0), finch_size(__active_22320_alt_22353, 1), finch_size(_G_L_22286, 1))
                                        _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                                    end
                                    _D_bucket_22280 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                    _count_22305 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    _condition_22314 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _D_bucket_prev_22281, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _condition_22314, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_2000922ad7e543539155b09a2ecc8463(D, _D_reached_22308, _lo_22306, _hi_22307, _D_bucket_prev_22281, __D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_dense_22356, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, _D_bucket_22280, _count_22305, _condition_22314, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_22308, 0), finch_size(_D_reached_22308, 1), finch_size(_D_bucket_22280, 0), finch_size(_D_bucket_22280, 1))
                                    _D_reached_22308 = glam_release!(_D_reached_22308, glam_args)
                                    _count_22305 = glam_release!(_count_22305, glam_args)
                                end
                                _condition_22314 = glam_release!(_condition_22314, glam_args)
                                break
                            end
                            _condition_22314 = glam_release!(_condition_22314, glam_args)
                            __active_22320_in_alt_22361 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22320_in_alt_22361, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_2ccd5aa00a9e45b7a917cd47821dd189(__active_22320_in_dense_22356, __D_bucket_22280_prev_22321, __active_22320_alt_22353, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, __active_22320_in_alt_22361)
                            __active_22320_in_dense_22356 = glam_release!(__active_22320_in_dense_22356, glam_args)
                            _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                            _D_bucket_prev_22281 = glam_release!(_D_bucket_prev_22281, glam_args)
                            if __active_22320_in_alt_22361[]
                                __active_22320_in_alt_22361 = glam_release!(__active_22320_in_alt_22361, glam_args)
                                _active_22320 = glam_release!(_active_22320, glam_args)
                                _active_22320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22320_alt_22353, 0), finch_size(__active_22320_alt_22353, 1), ))
                                (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, ) = kernel_323a995a25d94591af9df3e162b1316a(__active_22320_alt_22353, __D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22322, _bucket_22303, _delta_22278, _hi_22307, _lo_22306, _start_22279, D, _active_22320, finch_size(__active_22320_alt_22353, 0), finch_size(__active_22320_alt_22353, 1))
                                __active_22320_alt_22353 = glam_release!(__active_22320_alt_22353, glam_args)
                            else
                                __active_22320_in_alt_22361 = glam_release!(__active_22320_in_alt_22361, glam_args)
                                __active_22320_alt_22353 = glam_release!(__active_22320_alt_22353, glam_args)
                            end
                            break
                        end
                        _condition_22314 = glam_release!(_condition_22314, glam_args)
                        _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                        _D_bucket_22280 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, D, ) = kernel_5e3ec360fc2f4d9ca809df62581b5239(D, _lo_22306, _hi_22307, __D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, _D_bucket_22280, finch_size(D, 0), finch_size(D, 1))
                        _hi_22307 = glam_release!(_hi_22307, glam_args)
                        _lo_22306 = glam_release!(_lo_22306, glam_args)
                        if __active_22322_in_dense_22365[]
                            __active_22322_in_dense_22365 = glam_release!(__active_22322_in_dense_22365, glam_args)
                            _active_22322 = glam_release!(_active_22322, glam_args)
                            _active_22322 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_22280_prev_22321, 0), finch_size(__D_bucket_22280_prev_22321, 1), ))
                            __active_22322_nnz_22368 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __active_22322_use_dense_22366 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_22322_to_sparse_22367 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_to_sparse_22367, __active_22322_use_dense_22366, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, D, ) = kernel_e7d3d98720c44137b5119da9319a230e(__D_bucket_22280_prev_22321, _D_bucket_22280, __active_22322_alt_22362, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _start_22279, D, _active_22322, __active_22322_nnz_22368, __active_22322_use_dense_22366, __active_22322_to_sparse_22367, finch_size(__D_bucket_22280_prev_22321, 0), finch_size(__D_bucket_22280_prev_22321, 1), finch_size(_active_22322, 0), finch_size(_active_22322, 1))
                            __active_22322_nnz_22368 = glam_release!(__active_22322_nnz_22368, glam_args)
                            if __active_22322_to_sparse_22367[]
                                __active_22322_to_sparse_22367 = glam_release!(__active_22322_to_sparse_22367, glam_args)
                                __active_22322_alt_22362 = glam_release!(__active_22322_alt_22362, glam_args)
                                __active_22322_alt_22362 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22322, 0), finch_size(_active_22322, 1), ))
                                (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_use_dense_22366, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, D, ) = kernel_8a14026223ff48cebe16be62feef8092(_active_22322, __D_bucket_22280_prev_22321, __active_22322_use_dense_22366, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _start_22279, D, __active_22322_alt_22362, finch_size(_active_22322, 0), finch_size(_active_22322, 1))
                            else
                                __active_22322_to_sparse_22367 = glam_release!(__active_22322_to_sparse_22367, glam_args)
                            end
                        else
                            __active_22322_in_dense_22365 = glam_release!(__active_22322_in_dense_22365, glam_args)
                            __active_22322_alt_22362 = glam_release!(__active_22322_alt_22362, glam_args)
                            __active_22322_alt_22362 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_22280_prev_22321, 0), finch_size(__D_bucket_22280_prev_22321, 1), ))
                            (__D_bucket_22280_prev_22321, __active_22322_alt_22362, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, D, ) = kernel_a7333d81645e491ca2157d665bf3abef(__D_bucket_22280_prev_22321, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, D, __active_22322_alt_22362, finch_size(__D_bucket_22280_prev_22321, 0), finch_size(__D_bucket_22280_prev_22321, 1))
                            __active_22322_stored_22369 = glam_dimension_size(__active_22322_alt_22362, 1)
                            __active_22322_use_dense_22366 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_use_dense_22366, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, D, ) = kernel_350ce99d991e445883d5054d82fc367b(__active_22322_stored_22369, __active_22322_alt_22362, __D_bucket_22280_prev_22321, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, D, __active_22322_use_dense_22366)
                            __active_22322_stored_22369 = glam_release!(__active_22322_stored_22369, glam_args)
                            if __active_22322_use_dense_22366[]
                                _active_22322 = glam_release!(_active_22322, glam_args)
                                _active_22322 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22322_alt_22362, 0), finch_size(__active_22322_alt_22362, 1), ))
                                (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_use_dense_22366, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, D, ) = kernel_7f8de48ea4fd43e5abf50201f4985542(__active_22322_alt_22362, __D_bucket_22280_prev_22321, __active_22322_use_dense_22366, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _start_22279, D, _active_22322, finch_size(__active_22322_alt_22362, 0), finch_size(__active_22322_alt_22362, 1))
                            end
                        end
                        __active_22322_in_dense_22365 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, __active_22322_use_dense_22366, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, D, ) = kernel_56244a1f70fc45a6aeb8295358c2796f(__active_22322_use_dense_22366, __D_bucket_22280_prev_22321, __active_22322_alt_22362, _D_bucket_22280, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, D, __active_22322_in_dense_22365)
                        if __active_22322_use_dense_22366[]
                            __active_22322_use_dense_22366 = glam_release!(__active_22322_use_dense_22366, glam_args)
                            _D_reached_heavy_22311 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22322, 0), finch_size(_G_H_22289, 1), ))
                            (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_reached_heavy_22311, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, D, ) = kernel_917e8334101f4f11bf31b64d14efebcf(_active_22322, _D_bucket_22280, __D_bucket_22280_prev_22321, _G_H_22289, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_L_22286, _active_22320, _bucket_22303, _delta_22278, _start_22279, D, _D_reached_heavy_22311, finch_size(_active_22322, 0), finch_size(_active_22322, 1), finch_size(_G_H_22289, 1))
                            _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                        else
                            __active_22322_use_dense_22366 = glam_release!(__active_22322_use_dense_22366, glam_args)
                            _D_reached_heavy_22311 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_22322_alt_22362, 0), finch_size(_G_H_22289, 1), ))
                            (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _D_reached_heavy_22311, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, D, ) = kernel_c18dc2d46e3e4817984863716db5e38c(__active_22322_alt_22362, _D_bucket_22280, __D_bucket_22280_prev_22321, _G_H_22289, __active_22322_in_dense_22365, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _delta_22278, _start_22279, D, _D_reached_heavy_22311, finch_size(__active_22322_alt_22362, 0), finch_size(__active_22322_alt_22362, 1), finch_size(_G_H_22289, 1))
                            _D_bucket_22280 = glam_release!(_D_bucket_22280, glam_args)
                        end
                        _remaining_22304 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_22315 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _bucket_22303, _condition_22315, _delta_22278, _start_22279, D, ) = kernel_ea393db4d6314c389e564500ebe56d3b(D, _D_reached_heavy_22311, _bucket_22303, _start_22279, _delta_22278, __D_bucket_22280_prev_22321, __active_22322_alt_22362, __active_22322_in_dense_22365, _G_H_22289, _G_L_22286, _active_22320, _active_22322, _remaining_22304, _condition_22315, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_22311, 0), finch_size(_D_reached_heavy_22311, 1))
                        _D_reached_heavy_22311 = glam_release!(_D_reached_heavy_22311, glam_args)
                        _remaining_22304 = glam_release!(_remaining_22304, glam_args)
                    end
                    _condition_22315 = glam_release!(_condition_22315, glam_args)
                    break
                end
                _condition_22315 = glam_release!(_condition_22315, glam_args)
                __active_22322_in_alt_22370 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_22322_in_alt_22370, D, ) = kernel_97c80fee1c804db0a2e0797c62e5075b(__active_22322_in_dense_22365, D, __active_22322_in_alt_22370)
                __D_bucket_22280_prev_22321 = glam_release!(__D_bucket_22280_prev_22321, glam_args)
                __active_22322_alt_22362 = glam_release!(__active_22322_alt_22362, glam_args)
                __active_22322_in_dense_22365 = glam_release!(__active_22322_in_dense_22365, glam_args)
                _G_H_22289 = glam_release!(_G_H_22289, glam_args)
                _G_L_22286 = glam_release!(_G_L_22286, glam_args)
                _active_22320 = glam_release!(_active_22320, glam_args)
                _active_22322 = glam_release!(_active_22322, glam_args)
                _bucket_22303 = glam_release!(_bucket_22303, glam_args)
                _delta_22278 = glam_release!(_delta_22278, glam_args)
                _start_22279 = glam_release!(_start_22279, glam_args)
                if __active_22322_in_alt_22370[]
                    __active_22322_in_alt_22370 = glam_release!(__active_22322_in_alt_22370, glam_args)
                else
                    __active_22322_in_alt_22370 = glam_release!(__active_22322_in_alt_22370, glam_args)
                end
                break
            end
            _condition_22315 = glam_release!(_condition_22315, glam_args)
            _G_H_22289 = glam_release!(_G_H_22289, glam_args)
            _G_L_22286 = glam_release!(_G_L_22286, glam_args)
            _bucket_22303 = glam_release!(_bucket_22303, glam_args)
            _delta_22278 = glam_release!(_delta_22278, glam_args)
            _start_22279 = glam_release!(_start_22279, glam_args)
        end
    else
        _condition_22318 = glam_release!(_condition_22318, glam_args)
        _changed_22398 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_22398, D, G, ) = kernel_a8c3b0cec6a84b11bca8c0c27e0e23b4(D, G, _changed_22398)
        while _changed_22398[]
            _changed_22398 = glam_release!(_changed_22398, glam_args)
            _D_prev_22323 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_22333 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_22334 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_D_prev_22323, _init_arg_22333, _init_arg_22334, D, G, ) = kernel_6162c197be454b6aa37569f8f6e1773e(D, G, _D_prev_22323, _init_arg_22333, _init_arg_22334, finch_size(D, 0), finch_size(D, 1))
            _active_22324 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22333[]) * Int(_init_arg_22334[]))), Int(_init_arg_22334[])), Int(_init_arg_22333[])))
            _init_arg_22333 = glam_release!(_init_arg_22333, glam_args)
            _init_arg_22334 = glam_release!(_init_arg_22334, glam_args)
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_22372 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_22373 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_D_prev_22323, _init_arg_22372, _init_arg_22373, D, G, ) = kernel_db1c63e66d60440cbb12ca8db0ef08f4(D, G, _active_22324, _D_prev_22323, D_new, _init_arg_22372, _init_arg_22373, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _active_22324 = glam_release!(_active_22324, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_22324_alt_22371 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22372[]) * Int(_init_arg_22373[]))), Int(_init_arg_22373[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22372[]) + 1)), zeros(Bool, Int(_init_arg_22372[]) * Int(_init_arg_22373[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22372[])))
            _init_arg_22372 = glam_release!(_init_arg_22372, glam_args)
            _init_arg_22373 = glam_release!(_init_arg_22373, glam_args)
            __active_22324_in_dense_22374 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_22389 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_22324_alt_22371, __active_22324_in_dense_22374, _D_prev_22323, _changed_22389, D, G, ) = kernel_ed7f9dea50e24c7182e86ec0445e14a3(__active_22324_alt_22371, _D_prev_22323, D, G, __active_22324_in_dense_22374, _changed_22389)
            while _changed_22389[]
                _changed_22389 = glam_release!(_changed_22389, glam_args)
                _active_22324 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_22323, 0), finch_size(_D_prev_22323, 1), ))
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_22323, 0), finch_size(_D_prev_22323, 1), ))
                _changed_22380 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_22324_alt_22371, __active_22324_in_dense_22374, _D_prev_22323, _active_22324, _changed_22380, D, G, ) = kernel_b5d259e1f43a4c4d98b77919ff361506(_D_prev_22323, D, G, __active_22324_alt_22371, __active_22324_in_dense_22374, _active_22324, D_new, _changed_22380, finch_size(_D_prev_22323, 0), finch_size(_D_prev_22323, 1), finch_size(G, 1), finch_size(_active_22324, 0), finch_size(_active_22324, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                D_new = glam_release!(D_new, glam_args)
                while _changed_22380[]
                    _changed_22380 = glam_release!(_changed_22380, glam_args)
                    __D_prev_22323_prev_22381 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_22323, 0), finch_size(_D_prev_22323, 1), ))
                    (__D_prev_22323_prev_22381, __active_22324_alt_22371, __active_22324_in_dense_22374, _D_prev_22323, _active_22324, D, G, ) = kernel_5d69d0a5e5674d88af12c95f03cedb55(_D_prev_22323, __active_22324_alt_22371, __active_22324_in_dense_22374, _active_22324, D, G, __D_prev_22323_prev_22381, finch_size(_D_prev_22323, 0), finch_size(_D_prev_22323, 1))
                    if __active_22324_in_dense_22374[]
                        __active_22324_in_dense_22374 = glam_release!(__active_22324_in_dense_22374, glam_args)
                        _active_22324 = glam_release!(_active_22324, glam_args)
                        _active_22324 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_22323, 0), finch_size(_D_prev_22323, 1), ))
                        __active_22324_nnz_22377 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __active_22324_use_dense_22375 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_22324_to_sparse_22376 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_22323_prev_22381, __active_22324_alt_22371, __active_22324_to_sparse_22376, __active_22324_use_dense_22375, _D_prev_22323, _active_22324, D, G, ) = kernel_e550dccb8e3842519acc686ac70deb3f(_D_prev_22323, D, __D_prev_22323_prev_22381, __active_22324_alt_22371, G, _active_22324, __active_22324_nnz_22377, __active_22324_use_dense_22375, __active_22324_to_sparse_22376, finch_size(_D_prev_22323, 0), finch_size(_D_prev_22323, 1), finch_size(_active_22324, 0), finch_size(_active_22324, 1))
                        __active_22324_nnz_22377 = glam_release!(__active_22324_nnz_22377, glam_args)
                        if __active_22324_to_sparse_22376[]
                            __active_22324_to_sparse_22376 = glam_release!(__active_22324_to_sparse_22376, glam_args)
                            __active_22324_alt_22371 = glam_release!(__active_22324_alt_22371, glam_args)
                            __active_22324_alt_22371 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22324, 0), finch_size(_active_22324, 1), ))
                            (__D_prev_22323_prev_22381, __active_22324_alt_22371, __active_22324_use_dense_22375, _D_prev_22323, _active_22324, D, G, ) = kernel_e65aa04a1f9848fcb6976cd69f8deef8(_active_22324, __D_prev_22323_prev_22381, __active_22324_use_dense_22375, _D_prev_22323, D, G, __active_22324_alt_22371, finch_size(_active_22324, 0), finch_size(_active_22324, 1))
                        else
                            __active_22324_to_sparse_22376 = glam_release!(__active_22324_to_sparse_22376, glam_args)
                        end
                    else
                        __active_22324_in_dense_22374 = glam_release!(__active_22324_in_dense_22374, glam_args)
                        __active_22324_alt_22371 = glam_release!(__active_22324_alt_22371, glam_args)
                        __active_22324_alt_22371 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_22323, 0), finch_size(_D_prev_22323, 1), ))
                        (__D_prev_22323_prev_22381, __active_22324_alt_22371, _D_prev_22323, _active_22324, D, G, ) = kernel_8d2142dcf0304abeb61de2c783fd97b7(_D_prev_22323, D, __D_prev_22323_prev_22381, _active_22324, G, __active_22324_alt_22371, finch_size(_D_prev_22323, 0), finch_size(_D_prev_22323, 1))
                        __active_22324_stored_22378 = glam_dimension_size(__active_22324_alt_22371, 1)
                        __active_22324_use_dense_22375 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_22323_prev_22381, __active_22324_alt_22371, __active_22324_use_dense_22375, _D_prev_22323, _active_22324, D, G, ) = kernel_475a0c4a49c74f50b01861e8a840e9f2(__active_22324_stored_22378, __active_22324_alt_22371, __D_prev_22323_prev_22381, _D_prev_22323, _active_22324, D, G, __active_22324_use_dense_22375)
                        __active_22324_stored_22378 = glam_release!(__active_22324_stored_22378, glam_args)
                        if __active_22324_use_dense_22375[]
                            _active_22324 = glam_release!(_active_22324, glam_args)
                            _active_22324 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22324_alt_22371, 0), finch_size(__active_22324_alt_22371, 1), ))
                            (__D_prev_22323_prev_22381, __active_22324_alt_22371, __active_22324_use_dense_22375, _D_prev_22323, _active_22324, D, G, ) = kernel_dd535863385c4808a55c9326565e8dd3(__active_22324_alt_22371, __D_prev_22323_prev_22381, __active_22324_use_dense_22375, _D_prev_22323, D, G, _active_22324, finch_size(__active_22324_alt_22371, 0), finch_size(__active_22324_alt_22371, 1))
                        end
                    end
                    __active_22324_in_dense_22374 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_prev_22323_prev_22381, __active_22324_alt_22371, __active_22324_in_dense_22374, __active_22324_use_dense_22375, _D_prev_22323, _active_22324, D, G, ) = kernel_2354070712cc4bffac6eed564a085b9f(__active_22324_use_dense_22375, __D_prev_22323_prev_22381, __active_22324_alt_22371, _D_prev_22323, _active_22324, D, G, __active_22324_in_dense_22374)
                    if __active_22324_use_dense_22375[]
                        __active_22324_use_dense_22375 = glam_release!(__active_22324_use_dense_22375, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_22324, 0), finch_size(G, 1), ))
                        (__D_prev_22323_prev_22381, __active_22324_alt_22371, __active_22324_in_dense_22374, _D_prev_22323, _active_22324, D, D_new, G, ) = kernel_709b0b10cae440e8b50208a3614a52d7(_active_22324, D, _D_prev_22323, G, __D_prev_22323_prev_22381, __active_22324_alt_22371, __active_22324_in_dense_22374, D_new, finch_size(_active_22324, 0), finch_size(_active_22324, 1), finch_size(G, 1))
                    else
                        __active_22324_use_dense_22375 = glam_release!(__active_22324_use_dense_22375, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22324_alt_22371, 0), finch_size(G, 1), ))
                        (__D_prev_22323_prev_22381, __active_22324_alt_22371, __active_22324_in_dense_22374, _D_prev_22323, _active_22324, D, D_new, G, ) = kernel_34cc36d9a2e34a67a40643f42aa9c318(__active_22324_alt_22371, D, _D_prev_22323, G, __D_prev_22323_prev_22381, __active_22324_in_dense_22374, _active_22324, D_new, finch_size(__active_22324_alt_22371, 0), finch_size(__active_22324_alt_22371, 1), finch_size(G, 1))
                    end
                    __D_prev_22323_changed_22384 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_22388 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_22380 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_22324_alt_22371, __active_22324_in_dense_22374, _D_prev_22323, _active_22324, _changed_22380, D, G, ) = kernel_3f494afe458b4347851c38468d6cea06(D, D_new, _D_prev_22323, __D_prev_22323_prev_22381, __active_22324_alt_22371, __active_22324_in_dense_22374, _active_22324, G, __D_prev_22323_changed_22384, _D_changed_22388, _changed_22380, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_22323, 0), finch_size(_D_prev_22323, 1))
                    __D_prev_22323_changed_22384 = glam_release!(__D_prev_22323_changed_22384, glam_args)
                    __D_prev_22323_prev_22381 = glam_release!(__D_prev_22323_prev_22381, glam_args)
                    _D_changed_22388 = glam_release!(_D_changed_22388, glam_args)
                    D_new = glam_release!(D_new, glam_args)
                end
                _changed_22380 = glam_release!(_changed_22380, glam_args)
                break
            end
            _changed_22389 = glam_release!(_changed_22389, glam_args)
            __active_22324_in_alt_22379 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_22324_in_alt_22379, D, ) = kernel_97c80fee1c804db0a2e0797c62e5075b(__active_22324_in_dense_22374, D, __active_22324_in_alt_22379)
            __active_22324_alt_22371 = glam_release!(__active_22324_alt_22371, glam_args)
            __active_22324_in_dense_22374 = glam_release!(__active_22324_in_dense_22374, glam_args)
            _D_prev_22323 = glam_release!(_D_prev_22323, glam_args)
            _active_22324 = glam_release!(_active_22324, glam_args)
            if __active_22324_in_alt_22379[]
                __active_22324_in_alt_22379 = glam_release!(__active_22324_in_alt_22379, glam_args)
            else
                __active_22324_in_alt_22379 = glam_release!(__active_22324_in_alt_22379, glam_args)
            end
            break
        end
        _changed_22398 = glam_release!(_changed_22398, glam_args)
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
