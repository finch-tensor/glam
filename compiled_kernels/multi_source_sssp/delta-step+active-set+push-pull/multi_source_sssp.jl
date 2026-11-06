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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#28142 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#28143 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#28143, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#28107 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28108 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#28103, #init_arg#28107, #init_arg#28108, #start#28104, D, G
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#28117 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#28141 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#28105, #condition#28141, #delta#28103, #start#28104, D, G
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
# arguments: #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#28119 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28127 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#28150 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28151 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#28118, #condition#28127, #delta#28103, #init_arg#28150, #init_arg#28151, #start#28104, D, G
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
# arguments: #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#28120 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28126 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, #D_bucket#28105, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #condition#28126, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_25940f8ea34b45ac8195c4fd7303d65e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v25,v26)
        v12[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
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
# arguments: #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#28208 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#28209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#28210 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, #D_bucket#28105, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #push_pull_condition#28210, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_5d0275fd26b94b81bfc5db1247aa764d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v15 .= Inf
        for v31 = 1:v19
            for v32 = 1:v20
                v15[v32,v31] <<Finch.initwrite(Inf)>>= v0[v32,v31]
            end
        end
        v16[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(finch_size(v0,1),v2[]),1))
        v17[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v3,0)),1)) * max(v4[],1))
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v2,v5,v6,v7,v0,v15,v1,v4,v8,v9,v10,v11,v12,v18,v13,v14,v3
    end
end)

# block kernel 6
# arguments: #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#28529 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, #D_bucket_prev#28106, #D_reached#28123, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_45c1f76e246845d69b34145feb19f308(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, #D_bucket_prev#28106, #D_reached#28123, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_407eefe2567b4035b072c55196349793(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#28120 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28126 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#28161 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28162 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, #D_bucket#28105, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #condition#28126, #delta#28103, #hi#28122, #init_arg#28161, #init_arg#28162, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_0b31ab8b9e164231b69514bb45ea418c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v33,v34)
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
        v19[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        v20[] <<Finch.initwrite(0)>>= finch_size(v5,1)
        return v6,v7,v8,v9,v16,v4,v10,v11,v5,v12,v18,v13,v3,v19,v20,v2,v14,v0,v15
    end
end)

# block kernel 9
# arguments: ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28126 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_dense#28163, #D_bucket#28105, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #condition#28126, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_acdb93a0ca994d8bb1bef5eeac3e9f44(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 10
# arguments: #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#28214 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#28215 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#28216 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_dense#28163, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #push_pull_condition#28216, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_8451cd81f077496c8e27b3038bf89e23(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v33,v34)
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
        v18[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v17,0),1) * max(finch_size(v2,0),1)) * max(min(finch_size(v17,1),v3[]),1))
        v19[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v17,0),1) * max(min(finch_size(v17,1),finch_size(v4,0)),1)) * max(v5[],1))
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v3,v7,v8,v9,v10,v0,v2,v5,v17,v11,v12,v13,v14,v20,v15,v16,v4
    end
end)

# block kernel 11
# arguments: #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#28848 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_dense#28163, #D_bucket_prev#28106, #D_reached#28123, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_b49fb6413d8646c3a439512c14fe0d95(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_dense#28163, #D_bucket_prev#28106, #D_reached#28123, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_84f63a538bfd4fe29193128c02ec8ee6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#28120 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28126 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_dense#28163, #D_bucket#28105, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #condition#28126, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_a8527fc48a9d4af587a39f4ee4f08070(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v35,v36)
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
# arguments: #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_nnz#28166 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28144_use_dense#28164 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28144_to_sparse#28165 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_to_sparse#28165, ##active#28144_use_dense#28164, #D_bucket#28105, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_a736170cd11e446abb2632fd47794602(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v32,v33)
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
        v18[] <<Finch.initwrite(false)>>= (v17[] > (0.1 * (finch_size(v16,0) * finch_size(v16,1))))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v19,v18,v1,v0,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 15
# arguments: #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_use_dense#28164 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_use_dense#28164, #D_bucket#28105, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_c86bd20461b54976a5ed8bbef2527861(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, #D_bucket#28105, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_8424f98d0d034e7981437dd317c8eda2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: ##active#28144_stored#28167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_use_dense#28164 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_use_dense#28164, #D_bucket#28105, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_3f984bcc1cc3477e9c26d07bb38b491d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v1,v18,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 18
# arguments: ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_use_dense#28164 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_use_dense#28164, #D_bucket#28105, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_ac04a7d45b054361a62c5a7c3826081e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: ##active#28144_use_dense#28164 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_dense#28163, ##active#28144_use_dense#28164, #D_bucket#28105, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_ffe7ff3b45c7430d91481a76fc112f44(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v18,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 20
# arguments: #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#28220 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#28221 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#28222 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_dense#28163, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #push_pull_condition#28222, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_6f06eb551a374beca9ca85d498f69eef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        for v35 = 1:v21
            for v36 = 1:v22
                if !isequal(v0[v36,v35],Inf)
                    v2[v36,v35] := v1[v36,v35]
                end
            end
        end
        v18[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v3,0),1)) * max(min(finch_size(v0,1),v4[]),1))
        v19[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v5,0)),1)) * max(v6[],1))
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v7,v8,v4,v9,v10,v11,v2,v3,v6,v0,v12,v13,v14,v15,v20,v16,v17,v5
    end
end)

# block kernel 21
# arguments: #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#29511 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_dense#28163, #D_bucket_prev#28106, #D_reached#28123, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
# reuses kernel_b49fb6413d8646c3a439512c14fe0d95

# block kernel 22
# arguments: #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_dense#28163, #D_bucket_prev#28106, #D_reached#28123, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
# reuses kernel_84f63a538bfd4fe29193128c02ec8ee6

# block kernel 23
# arguments: ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_dense#28163, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_68a03d43c799496f9a0b64a176a458e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#28144_alt#28160_stored#28224 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#28227 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#28228 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#28229 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_dense#28163, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #push_pull_condition#28229, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_4920dafcdc564af7b49dcc21e6bf74c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v19[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v7,v8,v3,v0,v9,v10,v1,v5,v11,v12,v13,v14,v15,v20,v16,v17,v4
    end
end)

# block kernel 25
# arguments: ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#29674 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_dense#28163, #D_bucket_prev#28106, #D_reached#28123, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_3548a1c2e1de46c6923a3ac39ad812f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_dense#28163, #D_bucket_prev#28106, #D_reached#28123, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_12b1edacb7304b2ba06313c243c0eb9f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28123 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#28121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#28120 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28126 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_dense#28163, #D_bucket#28105, #D_bucket_prev#28106, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #condition#28126, #delta#28103, #hi#28122, #lo#28121, #start#28104, D, G
# reuses kernel_a8527fc48a9d4af587a39f4ee4f08070

# block kernel 28
# arguments: ##active#28144_in_dense#28163 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28144_in_alt#28168 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, ##active#28144_alt#28160, ##active#28144_in_alt#28168, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_e55744b912bb4476a4ac4bf46f232ed1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 29
# arguments: ##active#28144_alt#28160 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #delta#28103, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_b867f23e5564432b85278cda24c969ec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #bucket#28118 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28205_stored#28206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28211_stored#28212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28217_stored#28218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28223_stored#28225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28205 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28144 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#28119 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28127 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28205_stored#28206, ##G_T#28211_stored#28212, ##G_T#28217_stored#28218, ##G_T#28223_stored#28225, #G_T#28205, #G_stored#28207, #active#28144, #bucket#28118, #condition#28127, #delta#28103, #start#28104, D, G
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
    Finch.@finch_kernel function kernel_3898db29d9bf4fa7a0f70e8b31a7fe2e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#28129 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28140 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#28114, #G_L#28111, #bucket#28128, #condition#28140, #delta#28103, #start#28104, D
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

# block kernel 32
# arguments: #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#28130 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#28105, #G_H#28114, #G_L#28111, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 33
# arguments: #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#28154 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28155 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #bucket#28128, #delta#28103, #hi#28132, #init_arg#28154, #init_arg#28155, #lo#28131, #start#28104, D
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

# block kernel 34
# arguments: #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#28130 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#28170 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28171 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #init_arg#28170, #init_arg#28171, #lo#28131, #start#28104, D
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

# block kernel 35
# arguments: ##active#28145_alt#28169 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28172 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28145_alt#28169, ##active#28145_in_dense#28172, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 36
# arguments: #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28145_alt#28169 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28172 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#28130 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28145_alt#28169, ##active#28145_in_dense#28172, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 37
# arguments: #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28169 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_nnz#28175 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28145_use_dense#28173 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28145_to_sparse#28174 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28145_alt#28169, ##active#28145_to_sparse#28174, ##active#28145_use_dense#28173, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 38
# arguments: #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_use_dense#28173 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28169 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#28145_alt#28169, ##active#28145_use_dense#28173, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 39
# arguments: #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28169 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#28145_alt#28169, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 40
# arguments: ##active#28145_stored#28176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28145_alt#28169 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_use_dense#28173 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28145_alt#28169, ##active#28145_use_dense#28173, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 41
# arguments: ##active#28145_alt#28169 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_use_dense#28173 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#28145_alt#28169, ##active#28145_use_dense#28173, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 42
# arguments: ##active#28145_use_dense#28173 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28145_alt#28169 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28172 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28145_alt#28169, ##active#28145_in_dense#28172, ##active#28145_use_dense#28173, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 43
# arguments: #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28169 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28172 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#28145_alt#28169, ##active#28145_in_dense#28172, #D_bucket_prev#28106, #D_reached#28133, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 44
# arguments: ##active#28145_alt#28169 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28172 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#28145_alt#28169, ##active#28145_in_dense#28172, #D_bucket_prev#28106, #D_reached#28133, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 45
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28169 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28172 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#28130 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28145_alt#28169, ##active#28145_in_dense#28172, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 46
# arguments: ##active#28145_in_dense#28172 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_alt#28177 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28145_in_alt#28177, #G_H#28114, #G_L#28111, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 47
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#28156 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28157 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#28105_prev#28146, #D_bucket#28105, #G_H#28114, #G_L#28111, #bucket#28128, #delta#28103, #init_arg#28156, #init_arg#28157, #start#28104, D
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

# block kernel 48
# arguments: #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#28136 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#28129 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28140 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#28152 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28153 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#28105_prev#28146, #G_H#28114, #G_L#28111, #active#28147, #bucket#28128, #condition#28140, #delta#28103, #init_arg#28152, #init_arg#28153, #start#28104, D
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

# block kernel 49
# arguments: #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28140 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#28188 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28189 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#28105_prev#28146, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #condition#28140, #delta#28103, #init_arg#28188, #init_arg#28189, #start#28104, D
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

# block kernel 50
# arguments: ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28140 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #condition#28140, #delta#28103, #start#28104, D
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

# block kernel 51
# arguments: #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#28130 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 52
# arguments: #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#28130 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#28179 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28180 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #init_arg#28179, #init_arg#28180, #lo#28131, #start#28104, D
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

# block kernel 53
# arguments: ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28181 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_in_dense#28181, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 54
# arguments: #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#28130 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_in_dense#28181, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 55
# arguments: #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_nnz#28184 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28145_use_dense#28182 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28145_to_sparse#28183 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_to_sparse#28183, ##active#28145_use_dense#28182, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 56
# arguments: #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_use_dense#28182 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_use_dense#28182, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 57
# arguments: #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 58
# arguments: ##active#28145_stored#28185 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_use_dense#28182 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_use_dense#28182, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 59
# arguments: ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_use_dense#28182 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_use_dense#28182, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 60
# arguments: ##active#28145_use_dense#28182 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28181 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_in_dense#28181, ##active#28145_use_dense#28182, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 61
# arguments: #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_in_dense#28181, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket_prev#28106, #D_reached#28133, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 62
# arguments: ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_in_dense#28181, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket_prev#28106, #D_reached#28133, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 63
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#28130 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_in_dense#28181, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 64
# arguments: ##active#28145_in_dense#28181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_alt#28186 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_in_alt#28186, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 65
# arguments: ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #G_H#28114, #G_L#28111, #active#28145, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 66
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#28136 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#28129 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28140 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #condition#28140, #delta#28103, #start#28104, D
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

# block kernel 67
# arguments: #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#28130 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 68
# arguments: #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#28130 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#28179 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28180 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #init_arg#28179, #init_arg#28180, #lo#28131, #start#28104, D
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

# block kernel 69
# arguments: ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28181 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_in_dense#28181, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 70
# arguments: #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#28130 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_in_dense#28181, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 71
# arguments: #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_nnz#28184 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28145_use_dense#28182 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28145_to_sparse#28183 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_to_sparse#28183, ##active#28145_use_dense#28182, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 72
# arguments: #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_use_dense#28182 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_use_dense#28182, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 73
# arguments: #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 74
# arguments: ##active#28145_stored#28185 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_use_dense#28182 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_use_dense#28182, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 75
# arguments: ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_use_dense#28182 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_use_dense#28182, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 76
# arguments: ##active#28145_use_dense#28182 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28181 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_in_dense#28181, ##active#28145_use_dense#28182, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 77
# arguments: #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_in_dense#28181, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket_prev#28106, #D_reached#28133, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 78
# arguments: ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_in_dense#28181, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket_prev#28106, #D_reached#28133, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 79
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#28133 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#28106 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_dense#28181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#28130 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28139 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_in_dense#28181, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #D_bucket_prev#28106, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #condition#28139, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 80
# arguments: ##active#28145_in_dense#28181 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28145_in_alt#28186 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28145_alt#28178, ##active#28145_in_alt#28186, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 81
# arguments: ##active#28145_alt#28178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #hi#28132, #lo#28131, #start#28104, D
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

# block kernel 82
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#28131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#28132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_bucket#28105, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #start#28104, D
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

# block kernel 83
# arguments: ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_nnz#28193 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28147_use_dense#28191 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28147_to_sparse#28192 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_to_sparse#28192, ##active#28147_use_dense#28191, #D_bucket#28105, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #start#28104, D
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

# block kernel 84
# arguments: #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_use_dense#28191 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_use_dense#28191, #D_bucket#28105, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #start#28104, D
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

# block kernel 85
# arguments: ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, #D_bucket#28105, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #start#28104, D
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

# block kernel 86
# arguments: ##active#28147_stored#28194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_use_dense#28191 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_use_dense#28191, #D_bucket#28105, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #start#28104, D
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

# block kernel 87
# arguments: ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_use_dense#28191 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_use_dense#28191, #D_bucket#28105, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #start#28104, D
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

# block kernel 88
# arguments: ##active#28147_use_dense#28191 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_in_dense#28190, ##active#28147_use_dense#28191, #D_bucket#28105, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #start#28104, D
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

# block kernel 89
# arguments: #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#28136 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_reached_heavy#28136, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #start#28104, D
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

# block kernel 90
# arguments: ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#28105 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#28136 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #D_reached_heavy#28136, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #delta#28103, #start#28104, D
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

# block kernel 91
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#28136 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#28128 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#28104 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#28103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#28105_prev#28146 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_alt#28187 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#28114 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#28111 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28145 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28147 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#28129 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#28140 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#28105_prev#28146, ##active#28147_alt#28187, ##active#28147_in_dense#28190, #G_H#28114, #G_L#28111, #active#28145, #active#28147, #bucket#28128, #condition#28140, #delta#28103, #start#28104, D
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

# block kernel 92
# arguments: ##active#28147_in_dense#28190 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28147_in_alt#28195 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28147_in_alt#28195, D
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

# block kernel 93
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#28261 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#28261, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a8c3b0cec6a84b11bca8c0c27e0e23b4(v0,v1,v2)
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 94
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#28158 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28159 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#28148, #init_arg#28158, #init_arg#28159, D, G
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

# block kernel 95
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#28197 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28198 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#28148, #init_arg#28197, #init_arg#28198, D, G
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

# block kernel 96
# arguments: ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_in_dense#28199 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#28252 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28149_alt#28196, ##active#28149_in_dense#28199, #D_prev#28148, #changed#28252, D, G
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

# block kernel 97
# arguments: #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_in_dense#28199 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#28149_alt#28196, ##active#28149_in_dense#28199, #D_prev#28148, #active#28149, D, G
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
    Finch.@finch_kernel function kernel_9812ed6af2f448b286eeddc5a16c866e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12,v15,v16,v17,v18)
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
# arguments: ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_in_dense#28199 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#28243 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_in_dense#28199, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, #changed#28243, D, G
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
    Finch.@finch_kernel function kernel_7e803d7d7eb541e999c93567f35289b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 99
# arguments: #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_in_dense#28199 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#28148_prev#28244, ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_in_dense#28199, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, D, G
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
    Finch.@finch_kernel function kernel_201cb1674faa4b4f8589371ad1c082d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_nnz#28202 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28149_use_dense#28200 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28149_to_sparse#28201 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#28148_prev#28244, ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_to_sparse#28201, ##active#28149_use_dense#28200, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, D, G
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
    Finch.@finch_kernel function kernel_8df250f32ce548dfb35097b081f27d83(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v25,v26)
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
        v11[] <<Finch.initwrite(false)>>= (v10[] > (0.1 * (finch_size(v9,0) * finch_size(v9,1))))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v3,v4,v5,v12,v11,v0,v6,v7,v9,v1,v8
    end
end)

# block kernel 101
# arguments: #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_use_dense#28200 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#28148_prev#28244, ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_use_dense#28200, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, D, G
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
    Finch.@finch_kernel function kernel_fdd0da034f24414aa0e91f9c5b945d3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#28148_prev#28244, ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, D, G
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
    Finch.@finch_kernel function kernel_4deedf8d47cd42f096c2f7dcff7545a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: ##active#28149_stored#28203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_use_dense#28200 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#28148_prev#28244, ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_use_dense#28200, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, D, G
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
    Finch.@finch_kernel function kernel_a091778a281b4d53bade26ba1eeb8ed3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v1,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 104
# arguments: ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_use_dense#28200 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#28148_prev#28244, ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_use_dense#28200, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, D, G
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
    Finch.@finch_kernel function kernel_1c585c463fe2419c97a9fe83272e594d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: ##active#28149_use_dense#28200 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_in_dense#28199 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#28148_prev#28244, ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_in_dense#28199, ##active#28149_use_dense#28200, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, D, G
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
    Finch.@finch_kernel function kernel_f2b6d0cc7398404fbeb4e81f37fad850(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v11,v0,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 106
# arguments: #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_in_dense#28199 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#28233 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#28234 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#28235 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#28148_prev#28244, ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_in_dense#28199, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, #push_pull_condition#28235, D, G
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
    Finch.@finch_kernel function kernel_44355ffc322e452bb36d22e2d778f23a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                if !isequal(v0[v29,v28],Inf)
                    v2[v29,v28] := v1[v29,v28]
                end
            end
        end
        v11[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v3,0),1)) * max(min(finch_size(v0,1),v4[]),1))
        v12[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v5,0)),1)) * max(v6[],1))
        v13[] <<Finch.initwrite(false)>>= (v11[] <= v12[])
        return v7,v4,v8,v9,v10,v2,v3,v6,v0,v13,v1,v5
    end
end)

# block kernel 107
# arguments: #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_in_dense#28199 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#33405 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#28148_prev#28244, ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_in_dense#28199, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, D, D_new, G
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
    Finch.@finch_kernel function kernel_42fdab6bd1b8471281ef9340721fb8a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_in_dense#28199 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#28148_prev#28244, ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_in_dense#28199, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, D, D_new, G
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
    Finch.@finch_kernel function kernel_9e7be64d89ed406ebcb5128fc024993e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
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
# arguments: ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_in_dense#28199 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#28148_prev#28244, ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_in_dense#28199, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, D, G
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
    Finch.@finch_kernel function kernel_110e5a9f99804ff3bec72a98edd49967(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#28149_alt#28196_stored#28237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_in_dense#28199 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#28240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#28241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#28242 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#28148_prev#28244, ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_in_dense#28199, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, #push_pull_condition#28242, D, G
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
    Finch.@finch_kernel function kernel_b0c275ea2b11489db2ace9914f5de04d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v13[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v6,v7,v3,v0,v8,v9,v1,v5,v10,v14,v11,v4
    end
end)

# block kernel 111
# arguments: ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_in_dense#28199 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#33538 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#28148_prev#28244, ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_in_dense#28199, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, D, D_new, G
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
    Finch.@finch_kernel function kernel_c3711cb0a66c462ab0e4f0d3bfe57e3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_in_dense#28199 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#28148_prev#28244, ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_in_dense#28199, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, D, D_new, G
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
    Finch.@finch_kernel function kernel_496bc987ecad449bb8968e983d673e73(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28148 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#28148_prev#28244 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#28230_stored#28231 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#28236_stored#28238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28149_alt#28196 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_in_dense#28199 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#28230 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#28232 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#28149 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#28148_changed#28247 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#28251 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#28243 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#28230_stored#28231, ##G_T#28236_stored#28238, ##active#28149_alt#28196, ##active#28149_in_dense#28199, #D_prev#28148, #G_T#28230, #G_stored#28232, #active#28149, #changed#28243, D, G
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
    Finch.@finch_kernel function kernel_2a2ad7693bc94a77b64aa0ed5306b23d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
        v14[] <<Finch.initwrite(false)>>= Finch.or(v12[],v13[])
        return v4,v5,v6,v7,v2,v8,v9,v10,v14,v0,v11
    end
end)

# block kernel 114
# arguments: ##active#28149_in_dense#28199 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28149_in_alt#28204 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28149_in_alt#28204, D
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
    local D, _ok_28142, _condition_28143, _delta_28103, _start_28104, _init_arg_28107, _init_arg_28108, _D_bucket_28105, _ok_28117, _condition_28141, _bucket_28118, _remaining_28119, _condition_28127, _init_arg_28150, _init_arg_28151, _active_28144, _G_T_28205, _G_stored_28207, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _lo_28121, _hi_28122, _count_28120, _condition_28126, _D_bucket_prev_28106, _push_pull_cost_28208, _push_pull_cost_28209, _push_pull_condition_28210, _D_reached_28123, _short_circuit_28529, _init_arg_28161, _init_arg_28162, __active_28144_alt_28160, __active_28144_in_dense_28163, _push_pull_cost_28214, _push_pull_cost_28215, _push_pull_condition_28216, _short_circuit_28848, __active_28144_nnz_28166, __active_28144_use_dense_28164, __active_28144_to_sparse_28165, __active_28144_stored_28167, _push_pull_cost_28220, _push_pull_cost_28221, _push_pull_condition_28222, _short_circuit_29511, ___active_28144_alt_28160_stored_28224, _push_pull_cost_28227, _push_pull_cost_28228, _push_pull_condition_28229, _short_circuit_29674, __active_28144_in_alt_28168, _G_L_28111, _G_H_28114, _bucket_28128, _remaining_28129, _condition_28140, _lo_28131, _hi_28132, _count_28130, _condition_28139, _init_arg_28154, _init_arg_28155, _active_28145, _D_reached_28133, _init_arg_28170, _init_arg_28171, __active_28145_alt_28169, __active_28145_in_dense_28172, __active_28145_nnz_28175, __active_28145_use_dense_28173, __active_28145_to_sparse_28174, __active_28145_stored_28176, __active_28145_in_alt_28177, __D_bucket_28105_prev_28146, _init_arg_28156, _init_arg_28157, _active_28147, _D_reached_heavy_28136, _init_arg_28152, _init_arg_28153, _init_arg_28188, _init_arg_28189, __active_28147_alt_28187, __active_28147_in_dense_28190, _init_arg_28179, _init_arg_28180, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28145_nnz_28184, __active_28145_use_dense_28182, __active_28145_to_sparse_28183, __active_28145_stored_28185, __active_28145_in_alt_28186, __active_28147_nnz_28193, __active_28147_use_dense_28191, __active_28147_to_sparse_28192, __active_28147_stored_28194, __active_28147_in_alt_28195, _changed_28261, _D_prev_28148, _init_arg_28158, _init_arg_28159, _active_28149, D_new, _init_arg_28197, _init_arg_28198, __active_28149_alt_28196, __active_28149_in_dense_28199, _changed_28252, _G_T_28230, _G_stored_28232, __G_T_28230_stored_28231, __G_T_28236_stored_28238, _changed_28243, __D_prev_28148_prev_28244, __active_28149_nnz_28202, __active_28149_use_dense_28200, __active_28149_to_sparse_28201, __active_28149_stored_28203, _push_pull_cost_28233, _push_pull_cost_28234, _push_pull_condition_28235, _short_circuit_33405, ___active_28149_alt_28196_stored_28237, _push_pull_cost_28240, _push_pull_cost_28241, _push_pull_condition_28242, _short_circuit_33538, __D_prev_28148_changed_28247, _D_changed_28251, __active_28149_in_alt_28204
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_28142 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_28143 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_28143, D, G, ) = kernel_9dd0e53db1644671be479b2c5d392fe6(S, G, D, _ok_28142, _condition_28143, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_28142 = glam_release!(_ok_28142, glam_args)
    if _condition_28143[]
        _condition_28143 = glam_release!(_condition_28143, glam_args)
        _delta_28103 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_28104 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_28107 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _init_arg_28108 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        (_delta_28103, _init_arg_28107, _init_arg_28108, _start_28104, D, G, ) = kernel_7194e7170fb34369a192a2cfefbaf72d(D, G, _delta_28103, _start_28104, _init_arg_28107, _init_arg_28108, finch_size(D, 0), finch_size(D, 1))
        _D_bucket_28105 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_28107[]) * Int(_init_arg_28108[]))), Int(_init_arg_28108[])), Int(_init_arg_28107[])))
        _init_arg_28107 = glam_release!(_init_arg_28107, glam_args)
        _init_arg_28108 = glam_release!(_init_arg_28108, glam_args)
        _ok_28117 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_28141 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_28105, _condition_28141, _delta_28103, _start_28104, D, G, ) = kernel_b1f5f2a5aa4d4a12a0b77b84a8aa8a95(G, _delta_28103, _D_bucket_28105, _start_28104, D, _ok_28117, _condition_28141, finch_size(G, 0), finch_size(G, 1))
        _ok_28117 = glam_release!(_ok_28117, glam_args)
        if _condition_28141[]
            _condition_28141 = glam_release!(_condition_28141, glam_args)
            _bucket_28118 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_28119 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_28127 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_28150 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_28151 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_bucket_28118, _condition_28127, _delta_28103, _init_arg_28150, _init_arg_28151, _start_28104, D, G, ) = kernel_94eb24adad0d4be59747b09eb0e9f152(_D_bucket_28105, _delta_28103, _start_28104, D, G, _bucket_28118, _remaining_28119, _condition_28127, _init_arg_28150, _init_arg_28151)
            _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
            _remaining_28119 = glam_release!(_remaining_28119, glam_args)
            _active_28144 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_28150[]) * Int(_init_arg_28151[]))), Int(_init_arg_28151[])), Int(_init_arg_28150[])))
            _init_arg_28150 = glam_release!(_init_arg_28150, glam_args)
            _init_arg_28151 = glam_release!(_init_arg_28151, glam_args)
            _G_T_28205 = glam_transpose(G, (1, 0,))
            _G_stored_28207 = glam_dimension_size(G, 1)
            __G_T_28205_stored_28206 = glam_dimension_size(_G_T_28205, 1)
            __G_T_28211_stored_28212 = glam_dimension_size(_G_T_28205, 1)
            __G_T_28217_stored_28218 = glam_dimension_size(_G_T_28205, 1)
            __G_T_28223_stored_28225 = glam_dimension_size(_G_T_28205, 1)
            while _condition_28127[]
                _condition_28127 = glam_release!(_condition_28127, glam_args)
                _lo_28121 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_28122 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_28105 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_28120 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_28126 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _D_bucket_28105, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _condition_28126, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_25940f8ea34b45ac8195c4fd7303d65e(_start_28104, _bucket_28118, _delta_28103, D, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _G_T_28205, _G_stored_28207, _active_28144, G, _lo_28121, _hi_28122, _D_bucket_28105, _count_28120, _condition_28126, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1))
                _count_28120 = glam_release!(_count_28120, glam_args)
                while _condition_28126[]
                    _condition_28126 = glam_release!(_condition_28126, glam_args)
                    _D_bucket_prev_28106 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), ))
                    _push_pull_cost_28208 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_28209 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_28210 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _push_pull_condition_28210, _start_28104, D, G, ) = kernel_5d0275fd26b94b81bfc5db1247aa764d(_D_bucket_28105, _G_T_28205, __G_T_28205_stored_28206, G, _G_stored_28207, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, _D_bucket_prev_28106, _push_pull_cost_28208, _push_pull_cost_28209, _push_pull_condition_28210, finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1))
                    _push_pull_cost_28208 = glam_release!(_push_pull_cost_28208, glam_args)
                    _push_pull_cost_28209 = glam_release!(_push_pull_cost_28209, glam_args)
                    if _push_pull_condition_28210[]
                        _push_pull_condition_28210 = glam_release!(_push_pull_condition_28210, glam_args)
                        _D_reached_28123 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_28105, 0), finch_size(_G_T_28205, 0), ))
                        _short_circuit_28529 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _D_bucket_prev_28106, _D_reached_28123, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_45c1f76e246845d69b34145feb19f308(_D_bucket_28105, _G_T_28205, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _D_bucket_prev_28106, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, _D_reached_28123, _short_circuit_28529, finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), finch_size(_G_T_28205, 0))
                        _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                        _short_circuit_28529 = glam_release!(_short_circuit_28529, glam_args)
                    else
                        _push_pull_condition_28210 = glam_release!(_push_pull_condition_28210, glam_args)
                        _D_reached_28123 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_28105, 0), finch_size(G, 1), ))
                        (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _D_bucket_prev_28106, _D_reached_28123, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_407eefe2567b4035b072c55196349793(_D_bucket_28105, G, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, _D_reached_28123, finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), finch_size(G, 1))
                        _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                    end
                    _D_bucket_28105 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_28120 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_28126 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_28161 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_28162 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _condition_28126, _delta_28103, _hi_28122, _init_arg_28161, _init_arg_28162, _lo_28121, _start_28104, D, G, ) = kernel_0b31ab8b9e164231b69514bb45ea418c(D, _D_reached_28123, _lo_28121, _hi_28122, _D_bucket_prev_28106, _active_28144, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _G_T_28205, _G_stored_28207, _bucket_28118, _delta_28103, _start_28104, G, _D_bucket_28105, _count_28120, _condition_28126, _init_arg_28161, _init_arg_28162, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_28123, 0), finch_size(_D_reached_28123, 1), finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1))
                    _D_reached_28123 = glam_release!(_D_reached_28123, glam_args)
                    _count_28120 = glam_release!(_count_28120, glam_args)
                    __active_28144_alt_28160 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_28161[]) * Int(_init_arg_28162[]))), Int(_init_arg_28162[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_28161[]) + 1)), zeros(Bool, Int(_init_arg_28161[]) * Int(_init_arg_28162[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_28161[])))
                    _init_arg_28161 = glam_release!(_init_arg_28161, glam_args)
                    _init_arg_28162 = glam_release!(_init_arg_28162, glam_args)
                    __active_28144_in_dense_28163 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _condition_28126, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_acdb93a0ca994d8bb1bef5eeac3e9f44(__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _condition_28126, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, __active_28144_in_dense_28163)
                    while _condition_28126[]
                        _condition_28126 = glam_release!(_condition_28126, glam_args)
                        _active_28144 = glam_release!(_active_28144, glam_args)
                        _active_28144 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                        _push_pull_cost_28214 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_28215 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_28216 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _push_pull_condition_28216, _start_28104, D, G, ) = kernel_8451cd81f077496c8e27b3038bf89e23(_D_bucket_prev_28106, _D_bucket_28105, _G_T_28205, __G_T_28211_stored_28212, G, _G_stored_28207, __G_T_28205_stored_28206, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, _active_28144, _push_pull_cost_28214, _push_pull_cost_28215, _push_pull_condition_28216, finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), finch_size(_active_28144, 0), finch_size(_active_28144, 1))
                        _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                        _push_pull_cost_28214 = glam_release!(_push_pull_cost_28214, glam_args)
                        _push_pull_cost_28215 = glam_release!(_push_pull_cost_28215, glam_args)
                        if _push_pull_condition_28216[]
                            _push_pull_condition_28216 = glam_release!(_push_pull_condition_28216, glam_args)
                            _D_reached_28123 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_28144, 0), finch_size(_G_T_28205, 0), ))
                            _short_circuit_28848 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_prev_28106, _D_reached_28123, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_b49fb6413d8646c3a439512c14fe0d95(_active_28144, _G_T_28205, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_prev_28106, _G_stored_28207, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, _D_reached_28123, _short_circuit_28848, finch_size(_active_28144, 0), finch_size(_active_28144, 1), finch_size(_G_T_28205, 0))
                            _short_circuit_28848 = glam_release!(_short_circuit_28848, glam_args)
                        else
                            _push_pull_condition_28216 = glam_release!(_push_pull_condition_28216, glam_args)
                            _D_reached_28123 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_28144, 0), finch_size(G, 1), ))
                            (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_prev_28106, _D_reached_28123, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_84f63a538bfd4fe29193128c02ec8ee6(_active_28144, G, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, _D_reached_28123, finch_size(_active_28144, 0), finch_size(_active_28144, 1), finch_size(G, 1))
                        end
                        _D_bucket_28105 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _count_28120 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_28126 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _condition_28126, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_a8527fc48a9d4af587a39f4ee4f08070(D, _D_reached_28123, _lo_28121, _hi_28122, _D_bucket_prev_28106, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _start_28104, G, _D_bucket_28105, _count_28120, _condition_28126, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_28123, 0), finch_size(_D_reached_28123, 1), finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1))
                        _D_reached_28123 = glam_release!(_D_reached_28123, glam_args)
                        _count_28120 = glam_release!(_count_28120, glam_args)
                        while _condition_28126[]
                            _condition_28126 = glam_release!(_condition_28126, glam_args)
                            if __active_28144_in_dense_28163[]
                                __active_28144_in_dense_28163 = glam_release!(__active_28144_in_dense_28163, glam_args)
                                _active_28144 = glam_release!(_active_28144, glam_args)
                                _active_28144 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                                __active_28144_nnz_28166 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_28144_use_dense_28164 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_28144_to_sparse_28165 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_to_sparse_28165, __active_28144_use_dense_28164, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_a736170cd11e446abb2632fd47794602(_D_bucket_prev_28106, _D_bucket_28105, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, _G_T_28205, _G_stored_28207, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, _active_28144, __active_28144_nnz_28166, __active_28144_use_dense_28164, __active_28144_to_sparse_28165, finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), finch_size(_active_28144, 0), finch_size(_active_28144, 1))
                                __active_28144_nnz_28166 = glam_release!(__active_28144_nnz_28166, glam_args)
                                if __active_28144_to_sparse_28165[]
                                    __active_28144_to_sparse_28165 = glam_release!(__active_28144_to_sparse_28165, glam_args)
                                    __active_28144_alt_28160 = glam_release!(__active_28144_alt_28160, glam_args)
                                    __active_28144_alt_28160 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_28144, 0), finch_size(_active_28144, 1), ))
                                    (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_use_dense_28164, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_c86bd20461b54976a5ed8bbef2527861(_active_28144, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_use_dense_28164, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, __active_28144_alt_28160, finch_size(_active_28144, 0), finch_size(_active_28144, 1))
                                else
                                    __active_28144_to_sparse_28165 = glam_release!(__active_28144_to_sparse_28165, glam_args)
                                end
                            else
                                __active_28144_in_dense_28163 = glam_release!(__active_28144_in_dense_28163, glam_args)
                                __active_28144_alt_28160 = glam_release!(__active_28144_alt_28160, glam_args)
                                __active_28144_alt_28160 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                                (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_8424f98d0d034e7981437dd317c8eda2(_D_bucket_prev_28106, _D_bucket_28105, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, __active_28144_alt_28160, finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1))
                                __active_28144_stored_28167 = glam_dimension_size(__active_28144_alt_28160, 1)
                                __active_28144_use_dense_28164 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_use_dense_28164, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_3f984bcc1cc3477e9c26d07bb38b491d(__active_28144_stored_28167, __active_28144_alt_28160, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, __active_28144_use_dense_28164)
                                __active_28144_stored_28167 = glam_release!(__active_28144_stored_28167, glam_args)
                                if __active_28144_use_dense_28164[]
                                    _active_28144 = glam_release!(_active_28144, glam_args)
                                    _active_28144 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_28144_alt_28160, 0), finch_size(__active_28144_alt_28160, 1), ))
                                    (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_use_dense_28164, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_ac04a7d45b054361a62c5a7c3826081e(__active_28144_alt_28160, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_use_dense_28164, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, _active_28144, finch_size(__active_28144_alt_28160, 0), finch_size(__active_28144_alt_28160, 1))
                                end
                            end
                            __active_28144_in_dense_28163 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, __active_28144_use_dense_28164, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_ffe7ff3b45c7430d91481a76fc112f44(__active_28144_use_dense_28164, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, __active_28144_in_dense_28163)
                            if __active_28144_use_dense_28164[]
                                __active_28144_use_dense_28164 = glam_release!(__active_28144_use_dense_28164, glam_args)
                                _push_pull_cost_28220 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_cost_28221 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_condition_28222 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _push_pull_condition_28222, _start_28104, D, G, ) = kernel_6f06eb551a374beca9ca85d498f69eef(_active_28144, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, __G_T_28217_stored_28218, G, _G_stored_28207, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, _push_pull_cost_28220, _push_pull_cost_28221, _push_pull_condition_28222, finch_size(_active_28144, 0), finch_size(_active_28144, 1))
                                _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                                _push_pull_cost_28220 = glam_release!(_push_pull_cost_28220, glam_args)
                                _push_pull_cost_28221 = glam_release!(_push_pull_cost_28221, glam_args)
                                if _push_pull_condition_28222[]
                                    _push_pull_condition_28222 = glam_release!(_push_pull_condition_28222, glam_args)
                                    _D_reached_28123 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_28144, 0), finch_size(_G_T_28205, 0), ))
                                    _short_circuit_29511 = Finch.ShortCircuitScalar{Inf, Float64}()
                                    (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_prev_28106, _D_reached_28123, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_b49fb6413d8646c3a439512c14fe0d95(_active_28144, _G_T_28205, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_prev_28106, _G_stored_28207, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, _D_reached_28123, _short_circuit_29511, finch_size(_active_28144, 0), finch_size(_active_28144, 1), finch_size(_G_T_28205, 0))
                                    _short_circuit_29511 = glam_release!(_short_circuit_29511, glam_args)
                                else
                                    _push_pull_condition_28222 = glam_release!(_push_pull_condition_28222, glam_args)
                                    _D_reached_28123 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_28144, 0), finch_size(G, 1), ))
                                    (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_prev_28106, _D_reached_28123, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_84f63a538bfd4fe29193128c02ec8ee6(_active_28144, G, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, _D_reached_28123, finch_size(_active_28144, 0), finch_size(_active_28144, 1), finch_size(G, 1))
                                end
                            else
                                __active_28144_use_dense_28164 = glam_release!(__active_28144_use_dense_28164, glam_args)
                                (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_68a03d43c799496f9a0b64a176a458e1(__active_28144_alt_28160, _D_bucket_28105, _D_bucket_prev_28106, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_in_dense_28163, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, finch_size(__active_28144_alt_28160, 0), finch_size(__active_28144_alt_28160, 1))
                                _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                                ___active_28144_alt_28160_stored_28224 = glam_dimension_size(__active_28144_alt_28160, 1)
                                _push_pull_cost_28227 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_cost_28228 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_condition_28229 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _push_pull_condition_28229, _start_28104, D, G, ) = kernel_4920dafcdc564af7b49dcc21e6bf74c9(__active_28144_alt_28160, _G_T_28205, ___active_28144_alt_28160_stored_28224, __G_T_28223_stored_28225, G, _G_stored_28207, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __active_28144_in_dense_28163, _D_bucket_prev_28106, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, _push_pull_cost_28227, _push_pull_cost_28228, _push_pull_condition_28229)
                                ___active_28144_alt_28160_stored_28224 = glam_release!(___active_28144_alt_28160_stored_28224, glam_args)
                                _push_pull_cost_28227 = glam_release!(_push_pull_cost_28227, glam_args)
                                _push_pull_cost_28228 = glam_release!(_push_pull_cost_28228, glam_args)
                                if _push_pull_condition_28229[]
                                    _push_pull_condition_28229 = glam_release!(_push_pull_condition_28229, glam_args)
                                    _D_reached_28123 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_28144_alt_28160, 0), finch_size(_G_T_28205, 0), ))
                                    _short_circuit_29674 = Finch.ShortCircuitScalar{Inf, Float64}()
                                    (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_prev_28106, _D_reached_28123, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_3548a1c2e1de46c6923a3ac39ad812f7(__active_28144_alt_28160, _G_T_28205, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_in_dense_28163, _D_bucket_prev_28106, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, _D_reached_28123, _short_circuit_29674, finch_size(__active_28144_alt_28160, 0), finch_size(__active_28144_alt_28160, 1), finch_size(_G_T_28205, 0))
                                    _short_circuit_29674 = glam_release!(_short_circuit_29674, glam_args)
                                else
                                    _push_pull_condition_28229 = glam_release!(_push_pull_condition_28229, glam_args)
                                    _D_reached_28123 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_28144_alt_28160, 0), finch_size(G, 1), ))
                                    (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_prev_28106, _D_reached_28123, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_12b1edacb7304b2ba06313c243c0eb9f(__active_28144_alt_28160, G, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_in_dense_28163, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, _D_reached_28123, finch_size(__active_28144_alt_28160, 0), finch_size(__active_28144_alt_28160, 1), finch_size(G, 1))
                                end
                            end
                            _D_bucket_28105 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_28120 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_28126 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _D_bucket_28105, _D_bucket_prev_28106, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _condition_28126, _delta_28103, _hi_28122, _lo_28121, _start_28104, D, G, ) = kernel_a8527fc48a9d4af587a39f4ee4f08070(D, _D_reached_28123, _lo_28121, _hi_28122, _D_bucket_prev_28106, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_dense_28163, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _start_28104, G, _D_bucket_28105, _count_28120, _condition_28126, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_28123, 0), finch_size(_D_reached_28123, 1), finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1))
                            _D_reached_28123 = glam_release!(_D_reached_28123, glam_args)
                            _count_28120 = glam_release!(_count_28120, glam_args)
                        end
                        _condition_28126 = glam_release!(_condition_28126, glam_args)
                        break
                    end
                    _condition_28126 = glam_release!(_condition_28126, glam_args)
                    __active_28144_in_alt_28168 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, __active_28144_in_alt_28168, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _start_28104, D, G, ) = kernel_e55744b912bb4476a4ac4bf46f232ed1(__active_28144_in_dense_28163, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, __active_28144_alt_28160, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _start_28104, D, G, __active_28144_in_alt_28168)
                    __active_28144_in_dense_28163 = glam_release!(__active_28144_in_dense_28163, glam_args)
                    _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                    _D_bucket_prev_28106 = glam_release!(_D_bucket_prev_28106, glam_args)
                    _hi_28122 = glam_release!(_hi_28122, glam_args)
                    _lo_28121 = glam_release!(_lo_28121, glam_args)
                    if __active_28144_in_alt_28168[]
                        __active_28144_in_alt_28168 = glam_release!(__active_28144_in_alt_28168, glam_args)
                        _active_28144 = glam_release!(_active_28144, glam_args)
                        _active_28144 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_28144_alt_28160, 0), finch_size(__active_28144_alt_28160, 1), ))
                        (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _delta_28103, _start_28104, D, G, ) = kernel_b867f23e5564432b85278cda24c969ec(__active_28144_alt_28160, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _G_T_28205, _G_stored_28207, _bucket_28118, _delta_28103, _start_28104, D, G, _active_28144, finch_size(__active_28144_alt_28160, 0), finch_size(__active_28144_alt_28160, 1))
                        __active_28144_alt_28160 = glam_release!(__active_28144_alt_28160, glam_args)
                    else
                        __active_28144_in_alt_28168 = glam_release!(__active_28144_in_alt_28168, glam_args)
                        __active_28144_alt_28160 = glam_release!(__active_28144_alt_28160, glam_args)
                    end
                    break
                end
                _condition_28126 = glam_release!(_condition_28126, glam_args)
                _remaining_28119 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_28127 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _G_T_28205, _G_stored_28207, _active_28144, _bucket_28118, _condition_28127, _delta_28103, _start_28104, D, G, ) = kernel_3898db29d9bf4fa7a0f70e8b31a7fe2e(_bucket_28118, D, _start_28104, _delta_28103, __G_T_28205_stored_28206, __G_T_28211_stored_28212, __G_T_28217_stored_28218, __G_T_28223_stored_28225, _G_T_28205, _G_stored_28207, _active_28144, G, _remaining_28119, _condition_28127, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                _hi_28122 = glam_release!(_hi_28122, glam_args)
                _lo_28121 = glam_release!(_lo_28121, glam_args)
                _remaining_28119 = glam_release!(_remaining_28119, glam_args)
            end
            _condition_28127 = glam_release!(_condition_28127, glam_args)
            __G_T_28205_stored_28206 = glam_release!(__G_T_28205_stored_28206, glam_args)
            __G_T_28211_stored_28212 = glam_release!(__G_T_28211_stored_28212, glam_args)
            __G_T_28217_stored_28218 = glam_release!(__G_T_28217_stored_28218, glam_args)
            __G_T_28223_stored_28225 = glam_release!(__G_T_28223_stored_28225, glam_args)
            _G_T_28205 = glam_release!(_G_T_28205, glam_args)
            _G_stored_28207 = glam_release!(_G_stored_28207, glam_args)
            _active_28144 = glam_release!(_active_28144, glam_args)
            _bucket_28118 = glam_release!(_bucket_28118, glam_args)
            _delta_28103 = glam_release!(_delta_28103, glam_args)
            _start_28104 = glam_release!(_start_28104, glam_args)
        else
            _condition_28141 = glam_release!(_condition_28141, glam_args)
            _G_L_28111 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_28114 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_28128 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_28129 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_28140 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_28114, _G_L_28111, _bucket_28128, _condition_28140, _delta_28103, _start_28104, D, ) = kernel_e4f371ad854b43829eb72752decef7e2(_delta_28103, G, _start_28104, D, _G_L_28111, _G_H_28114, _bucket_28128, _remaining_28129, _condition_28140, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
            _remaining_28129 = glam_release!(_remaining_28129, glam_args)
            while _condition_28140[]
                _condition_28140 = glam_release!(_condition_28140, glam_args)
                _lo_28131 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_28132 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_28105 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_28130 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_28139 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_28105, _G_H_28114, _G_L_28111, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_baf492ffa1ce452c9869982ac559197c(_start_28104, _bucket_28128, _delta_28103, D, _G_H_28114, _G_L_28111, _lo_28131, _hi_28132, _D_bucket_28105, _count_28130, _condition_28139, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1))
                _count_28130 = glam_release!(_count_28130, glam_args)
                while _condition_28139[]
                    _condition_28139 = glam_release!(_condition_28139, glam_args)
                    _D_bucket_prev_28106 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), ))
                    _init_arg_28154 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_28155 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _bucket_28128, _delta_28103, _hi_28132, _init_arg_28154, _init_arg_28155, _lo_28131, _start_28104, D, ) = kernel_fcc384ba0c5b4946b580602b974de851(_D_bucket_28105, _G_H_28114, _G_L_28111, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _D_bucket_prev_28106, _init_arg_28154, _init_arg_28155, finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1))
                    _active_28145 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_28154[]) * Int(_init_arg_28155[]))), Int(_init_arg_28155[])), Int(_init_arg_28154[])))
                    _init_arg_28154 = glam_release!(_init_arg_28154, glam_args)
                    _init_arg_28155 = glam_release!(_init_arg_28155, glam_args)
                    _D_reached_28133 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), ))
                    _count_28130 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_28139 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_28170 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_28171 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _init_arg_28170, _init_arg_28171, _lo_28131, _start_28104, D, ) = kernel_ba41bc7f93004b81a79de1ce724e882e(_D_bucket_28105, _G_L_28111, D, _lo_28131, _hi_28132, _D_bucket_prev_28106, _active_28145, _G_H_28114, _bucket_28128, _delta_28103, _start_28104, _D_reached_28133, _count_28130, _condition_28139, _init_arg_28170, _init_arg_28171, finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), finch_size(_G_L_28111, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_28133, 0), finch_size(_D_reached_28133, 1))
                    _D_reached_28133 = glam_release!(_D_reached_28133, glam_args)
                    _active_28145 = glam_release!(_active_28145, glam_args)
                    _count_28130 = glam_release!(_count_28130, glam_args)
                    __active_28145_alt_28169 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_28170[]) * Int(_init_arg_28171[]))), Int(_init_arg_28171[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_28170[]) + 1)), zeros(Bool, Int(_init_arg_28170[]) * Int(_init_arg_28171[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_28170[])))
                    _init_arg_28170 = glam_release!(_init_arg_28170, glam_args)
                    _init_arg_28171 = glam_release!(_init_arg_28171, glam_args)
                    __active_28145_in_dense_28172 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_28145_alt_28169, __active_28145_in_dense_28172, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_464c459dafef4c2ba20f0491cc1cee2b(__active_28145_alt_28169, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_in_dense_28172)
                    while _condition_28139[]
                        _condition_28139 = glam_release!(_condition_28139, glam_args)
                        _active_28145 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                        _D_reached_28133 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                        _count_28130 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_28139 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_28145_alt_28169, __active_28145_in_dense_28172, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_3d65de5448e2478a89a8aa7eb641075b(_D_bucket_prev_28106, _D_bucket_28105, _G_L_28111, D, _lo_28131, _hi_28132, __active_28145_alt_28169, __active_28145_in_dense_28172, _G_H_28114, _bucket_28128, _delta_28103, _start_28104, _active_28145, _D_reached_28133, _count_28130, _condition_28139, finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), finch_size(_G_L_28111, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_28145, 0), finch_size(_active_28145, 1), finch_size(_D_reached_28133, 0), finch_size(_D_reached_28133, 1))
                        _D_reached_28133 = glam_release!(_D_reached_28133, glam_args)
                        _count_28130 = glam_release!(_count_28130, glam_args)
                        while _condition_28139[]
                            _condition_28139 = glam_release!(_condition_28139, glam_args)
                            if __active_28145_in_dense_28172[]
                                __active_28145_in_dense_28172 = glam_release!(__active_28145_in_dense_28172, glam_args)
                                _active_28145 = glam_release!(_active_28145, glam_args)
                                _active_28145 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                                __active_28145_nnz_28175 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_28145_use_dense_28173 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_28145_to_sparse_28174 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_28145_alt_28169, __active_28145_to_sparse_28174, __active_28145_use_dense_28173, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_9becc2d11b3f4979a49767912135c6da(_D_bucket_prev_28106, _D_bucket_28105, __active_28145_alt_28169, _G_H_28114, _G_L_28111, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _active_28145, __active_28145_nnz_28175, __active_28145_use_dense_28173, __active_28145_to_sparse_28174, finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), finch_size(_active_28145, 0), finch_size(_active_28145, 1))
                                __active_28145_nnz_28175 = glam_release!(__active_28145_nnz_28175, glam_args)
                                if __active_28145_to_sparse_28174[]
                                    __active_28145_to_sparse_28174 = glam_release!(__active_28145_to_sparse_28174, glam_args)
                                    __active_28145_alt_28169 = glam_release!(__active_28145_alt_28169, glam_args)
                                    __active_28145_alt_28169 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_28145, 0), finch_size(_active_28145, 1), ))
                                    (__active_28145_alt_28169, __active_28145_use_dense_28173, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_70dde524aafe4f74afa5f48d7c2997f6(_active_28145, __active_28145_use_dense_28173, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_alt_28169, finch_size(_active_28145, 0), finch_size(_active_28145, 1))
                                else
                                    __active_28145_to_sparse_28174 = glam_release!(__active_28145_to_sparse_28174, glam_args)
                                end
                            else
                                __active_28145_in_dense_28172 = glam_release!(__active_28145_in_dense_28172, glam_args)
                                __active_28145_alt_28169 = glam_release!(__active_28145_alt_28169, glam_args)
                                __active_28145_alt_28169 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                                (__active_28145_alt_28169, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_9c3fe475560c48e6a58e52519e7f3752(_D_bucket_prev_28106, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_alt_28169, finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1))
                                __active_28145_stored_28176 = glam_dimension_size(__active_28145_alt_28169, 1)
                                __active_28145_use_dense_28173 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_28145_alt_28169, __active_28145_use_dense_28173, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_c5af143c7b314d6db804c6cfc360dddc(__active_28145_stored_28176, __active_28145_alt_28169, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_use_dense_28173)
                                __active_28145_stored_28176 = glam_release!(__active_28145_stored_28176, glam_args)
                                if __active_28145_use_dense_28173[]
                                    _active_28145 = glam_release!(_active_28145, glam_args)
                                    _active_28145 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_28145_alt_28169, 0), finch_size(__active_28145_alt_28169, 1), ))
                                    (__active_28145_alt_28169, __active_28145_use_dense_28173, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_91f7421b1acd4f459c73de1616d0f0bb(__active_28145_alt_28169, __active_28145_use_dense_28173, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _active_28145, finch_size(__active_28145_alt_28169, 0), finch_size(__active_28145_alt_28169, 1))
                                end
                            end
                            __active_28145_in_dense_28172 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_28145_alt_28169, __active_28145_in_dense_28172, __active_28145_use_dense_28173, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_d48877e66f5c4c128fb19c15d73ec732(__active_28145_use_dense_28173, __active_28145_alt_28169, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_in_dense_28172)
                            if __active_28145_use_dense_28173[]
                                __active_28145_use_dense_28173 = glam_release!(__active_28145_use_dense_28173, glam_args)
                                _D_reached_28133 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_28145, 0), finch_size(_G_L_28111, 1), ))
                                (__active_28145_alt_28169, __active_28145_in_dense_28172, _D_bucket_prev_28106, _D_reached_28133, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_0f574485dfca44d293ae91cb27084a23(_active_28145, _D_bucket_28105, _D_bucket_prev_28106, _G_L_28111, __active_28145_alt_28169, __active_28145_in_dense_28172, _G_H_28114, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _D_reached_28133, finch_size(_active_28145, 0), finch_size(_active_28145, 1), finch_size(_G_L_28111, 1))
                                _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                            else
                                __active_28145_use_dense_28173 = glam_release!(__active_28145_use_dense_28173, glam_args)
                                _D_reached_28133 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_28145_alt_28169, 0), finch_size(_G_L_28111, 1), ))
                                (__active_28145_alt_28169, __active_28145_in_dense_28172, _D_bucket_prev_28106, _D_reached_28133, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_ffd5bb245e244ffd84561d34a6ba1386(__active_28145_alt_28169, _D_bucket_28105, _D_bucket_prev_28106, _G_L_28111, __active_28145_in_dense_28172, _G_H_28114, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _D_reached_28133, finch_size(__active_28145_alt_28169, 0), finch_size(__active_28145_alt_28169, 1), finch_size(_G_L_28111, 1))
                                _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                            end
                            _D_bucket_28105 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_28130 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_28139 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_28145_alt_28169, __active_28145_in_dense_28172, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_97fd7d19cc29485293adfeba7e236673(D, _D_reached_28133, _lo_28131, _hi_28132, _D_bucket_prev_28106, __active_28145_alt_28169, __active_28145_in_dense_28172, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _start_28104, _D_bucket_28105, _count_28130, _condition_28139, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_28133, 0), finch_size(_D_reached_28133, 1), finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1))
                            _D_reached_28133 = glam_release!(_D_reached_28133, glam_args)
                            _count_28130 = glam_release!(_count_28130, glam_args)
                        end
                        _condition_28139 = glam_release!(_condition_28139, glam_args)
                        break
                    end
                    _condition_28139 = glam_release!(_condition_28139, glam_args)
                    __active_28145_in_alt_28177 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_28145_in_alt_28177, _G_H_28114, _G_L_28111, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_c00a324a891b48fbaed95dafb1ccd43f(__active_28145_in_dense_28172, _G_H_28114, _G_L_28111, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_in_alt_28177)
                    __active_28145_alt_28169 = glam_release!(__active_28145_alt_28169, glam_args)
                    __active_28145_in_dense_28172 = glam_release!(__active_28145_in_dense_28172, glam_args)
                    _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                    _D_bucket_prev_28106 = glam_release!(_D_bucket_prev_28106, glam_args)
                    _active_28145 = glam_release!(_active_28145, glam_args)
                    if __active_28145_in_alt_28177[]
                        __active_28145_in_alt_28177 = glam_release!(__active_28145_in_alt_28177, glam_args)
                    else
                        __active_28145_in_alt_28177 = glam_release!(__active_28145_in_alt_28177, glam_args)
                    end
                    break
                end
                _condition_28139 = glam_release!(_condition_28139, glam_args)
                _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                _D_bucket_28105 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_28105_prev_28146 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _init_arg_28156 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_28157 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_28105_prev_28146, _D_bucket_28105, _G_H_28114, _G_L_28111, _bucket_28128, _delta_28103, _init_arg_28156, _init_arg_28157, _start_28104, D, ) = kernel_25796bb85b744d55affc767b72ee7e81(D, _lo_28131, _hi_28132, _G_H_28114, _G_L_28111, _bucket_28128, _delta_28103, _start_28104, _D_bucket_28105, __D_bucket_28105_prev_28146, _init_arg_28156, _init_arg_28157, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1))
                _hi_28132 = glam_release!(_hi_28132, glam_args)
                _lo_28131 = glam_release!(_lo_28131, glam_args)
                _active_28147 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_28156[]) * Int(_init_arg_28157[]))), Int(_init_arg_28157[])), Int(_init_arg_28156[])))
                _init_arg_28156 = glam_release!(_init_arg_28156, glam_args)
                _init_arg_28157 = glam_release!(_init_arg_28157, glam_args)
                _D_reached_heavy_28136 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_28105, 0), finch_size(_G_H_28114, 1), ))
                _remaining_28129 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_28140 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_28152 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_28153 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_28105_prev_28146, _G_H_28114, _G_L_28111, _active_28147, _bucket_28128, _condition_28140, _delta_28103, _init_arg_28152, _init_arg_28153, _start_28104, D, ) = kernel_8a04336d818d48b58883fba9f68915a5(_D_bucket_28105, _G_H_28114, D, _bucket_28128, _start_28104, _delta_28103, __D_bucket_28105_prev_28146, _G_L_28111, _active_28147, _D_reached_heavy_28136, _remaining_28129, _condition_28140, _init_arg_28152, _init_arg_28153, finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), finch_size(_G_H_28114, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_28136, 0), finch_size(_D_reached_heavy_28136, 1))
                _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                _D_reached_heavy_28136 = glam_release!(_D_reached_heavy_28136, glam_args)
                _remaining_28129 = glam_release!(_remaining_28129, glam_args)
                _active_28145 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_28152[]) * Int(_init_arg_28153[]))), Int(_init_arg_28153[])), Int(_init_arg_28152[])))
                _init_arg_28152 = glam_release!(_init_arg_28152, glam_args)
                _init_arg_28153 = glam_release!(_init_arg_28153, glam_args)
                _init_arg_28188 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_28189 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_28105_prev_28146, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _condition_28140, _delta_28103, _init_arg_28188, _init_arg_28189, _start_28104, D, ) = kernel_3dfe43d725c64da9ab6f74c0a5dbe794(_active_28147, __D_bucket_28105_prev_28146, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _condition_28140, _delta_28103, _start_28104, D, _init_arg_28188, _init_arg_28189)
                _active_28147 = glam_release!(_active_28147, glam_args)
                __active_28147_alt_28187 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_28188[]) * Int(_init_arg_28189[]))), Int(_init_arg_28189[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_28188[]) + 1)), zeros(Bool, Int(_init_arg_28188[]) * Int(_init_arg_28189[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_28188[])))
                _init_arg_28188 = glam_release!(_init_arg_28188, glam_args)
                _init_arg_28189 = glam_release!(_init_arg_28189, glam_args)
                __active_28147_in_dense_28190 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _condition_28140, _delta_28103, _start_28104, D, ) = kernel_d5beaf7b46bc41cd999f9a9f6d90dd12(__D_bucket_28105_prev_28146, __active_28147_alt_28187, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _condition_28140, _delta_28103, _start_28104, D, __active_28147_in_dense_28190)
                while _condition_28140[]
                    _condition_28140 = glam_release!(_condition_28140, glam_args)
                    _lo_28131 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_28132 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_28105 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_28130 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_28139 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_201e75c13e544555bb6f638897c7333b(_start_28104, _bucket_28128, _delta_28103, D, __D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _lo_28131, _hi_28132, _D_bucket_28105, _count_28130, _condition_28139, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1))
                    _count_28130 = glam_release!(_count_28130, glam_args)
                    while _condition_28139[]
                        _condition_28139 = glam_release!(_condition_28139, glam_args)
                        _D_bucket_prev_28106 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), ))
                        _D_reached_28133 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), ))
                        _count_28130 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_28139 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_28179 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _init_arg_28180 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _D_bucket_prev_28106, _D_bucket_28105 = _D_bucket_28105, _D_bucket_prev_28106
                        (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _init_arg_28179, _init_arg_28180, _lo_28131, _start_28104, D, ) = kernel_193d2c32c9ec49ec89267743ff3f1f3c(_D_bucket_28105, _G_L_28111, D, _lo_28131, _hi_28132, _active_28145, __D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _bucket_28128, _delta_28103, _start_28104, _D_bucket_prev_28106, _D_reached_28133, _count_28130, _condition_28139, _init_arg_28179, _init_arg_28180, finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), finch_size(_G_L_28111, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), finch_size(_D_reached_28133, 0), finch_size(_D_reached_28133, 1))
                        _D_reached_28133 = glam_release!(_D_reached_28133, glam_args)
                        _count_28130 = glam_release!(_count_28130, glam_args)
                        __active_28145_alt_28178 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_28179[]) * Int(_init_arg_28180[]))), Int(_init_arg_28180[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_28179[]) + 1)), zeros(Bool, Int(_init_arg_28179[]) * Int(_init_arg_28180[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_28179[])))
                        _init_arg_28179 = glam_release!(_init_arg_28179, glam_args)
                        _init_arg_28180 = glam_release!(_init_arg_28180, glam_args)
                        __active_28145_in_dense_28181 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_63f6701637d148a5857484e9e8a61d83(__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_in_dense_28181)
                        while _condition_28139[]
                            _condition_28139 = glam_release!(_condition_28139, glam_args)
                            _active_28145 = glam_release!(_active_28145, glam_args)
                            _active_28145 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                            _D_reached_28133 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                            _count_28130 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_28139 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_54a45634cff94416b364f13918259d55(_D_bucket_prev_28106, _D_bucket_28105, _G_L_28111, D, _lo_28131, _hi_28132, __D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _bucket_28128, _delta_28103, _start_28104, _active_28145, _D_reached_28133, _count_28130, _condition_28139, finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), finch_size(_G_L_28111, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_28145, 0), finch_size(_active_28145, 1), finch_size(_D_reached_28133, 0), finch_size(_D_reached_28133, 1))
                            _D_reached_28133 = glam_release!(_D_reached_28133, glam_args)
                            _count_28130 = glam_release!(_count_28130, glam_args)
                            while _condition_28139[]
                                _condition_28139 = glam_release!(_condition_28139, glam_args)
                                if __active_28145_in_dense_28181[]
                                    __active_28145_in_dense_28181 = glam_release!(__active_28145_in_dense_28181, glam_args)
                                    _active_28145 = glam_release!(_active_28145, glam_args)
                                    _active_28145 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                                    __active_28145_nnz_28184 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    __active_28145_use_dense_28182 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_28145_to_sparse_28183 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_to_sparse_28183, __active_28145_use_dense_28182, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_0a7e6cefd4e7479fae0ed1dcbbf52184(_D_bucket_prev_28106, _D_bucket_28105, __D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _active_28145, __active_28145_nnz_28184, __active_28145_use_dense_28182, __active_28145_to_sparse_28183, finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), finch_size(_active_28145, 0), finch_size(_active_28145, 1))
                                    __active_28145_nnz_28184 = glam_release!(__active_28145_nnz_28184, glam_args)
                                    if __active_28145_to_sparse_28183[]
                                        __active_28145_to_sparse_28183 = glam_release!(__active_28145_to_sparse_28183, glam_args)
                                        __active_28145_alt_28178 = glam_release!(__active_28145_alt_28178, glam_args)
                                        __active_28145_alt_28178 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_28145, 0), finch_size(_active_28145, 1), ))
                                        (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_use_dense_28182, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_55a94646d76b4718b9fffea7983c9467(_active_28145, __D_bucket_28105_prev_28146, __active_28145_use_dense_28182, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_alt_28178, finch_size(_active_28145, 0), finch_size(_active_28145, 1))
                                    else
                                        __active_28145_to_sparse_28183 = glam_release!(__active_28145_to_sparse_28183, glam_args)
                                    end
                                else
                                    __active_28145_in_dense_28181 = glam_release!(__active_28145_in_dense_28181, glam_args)
                                    __active_28145_alt_28178 = glam_release!(__active_28145_alt_28178, glam_args)
                                    __active_28145_alt_28178 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                                    (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_757dd2bbcdd3422dab8f21a2b5d5d3ab(_D_bucket_prev_28106, _D_bucket_28105, __D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_alt_28178, finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1))
                                    __active_28145_stored_28185 = glam_dimension_size(__active_28145_alt_28178, 1)
                                    __active_28145_use_dense_28182 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_use_dense_28182, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_6dc69114b1bd4d4a92003218585d05c5(__active_28145_stored_28185, __active_28145_alt_28178, __D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_use_dense_28182)
                                    __active_28145_stored_28185 = glam_release!(__active_28145_stored_28185, glam_args)
                                    if __active_28145_use_dense_28182[]
                                        _active_28145 = glam_release!(_active_28145, glam_args)
                                        _active_28145 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_28145_alt_28178, 0), finch_size(__active_28145_alt_28178, 1), ))
                                        (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_use_dense_28182, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_3daba7b0ed1141a7b047edb942c13f08(__active_28145_alt_28178, __D_bucket_28105_prev_28146, __active_28145_use_dense_28182, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _active_28145, finch_size(__active_28145_alt_28178, 0), finch_size(__active_28145_alt_28178, 1))
                                    end
                                end
                                __active_28145_in_dense_28181 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28145_use_dense_28182, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_8dd13cc98892482788cad1c159e580f1(__active_28145_use_dense_28182, __D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_in_dense_28181)
                                if __active_28145_use_dense_28182[]
                                    __active_28145_use_dense_28182 = glam_release!(__active_28145_use_dense_28182, glam_args)
                                    _D_reached_28133 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_28145, 0), finch_size(_G_L_28111, 1), ))
                                    (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_prev_28106, _D_reached_28133, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_8c26e38d8a8a4d5b893c81170d6a4ff4(_active_28145, _D_bucket_28105, _D_bucket_prev_28106, _G_L_28111, __D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _D_reached_28133, finch_size(_active_28145, 0), finch_size(_active_28145, 1), finch_size(_G_L_28111, 1))
                                    _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                                else
                                    __active_28145_use_dense_28182 = glam_release!(__active_28145_use_dense_28182, glam_args)
                                    _D_reached_28133 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_28145_alt_28178, 0), finch_size(_G_L_28111, 1), ))
                                    (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_prev_28106, _D_reached_28133, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_a9701ecf6fa249db927fd40951d28570(__active_28145_alt_28178, _D_bucket_28105, _D_bucket_prev_28106, _G_L_28111, __D_bucket_28105_prev_28146, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _D_reached_28133, finch_size(__active_28145_alt_28178, 0), finch_size(__active_28145_alt_28178, 1), finch_size(_G_L_28111, 1))
                                    _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                                end
                                _D_bucket_28105 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                _count_28130 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_28139 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_43207215461e4fdfa52b98221d338e77(D, _D_reached_28133, _lo_28131, _hi_28132, _D_bucket_prev_28106, __D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _start_28104, _D_bucket_28105, _count_28130, _condition_28139, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_28133, 0), finch_size(_D_reached_28133, 1), finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1))
                                _D_reached_28133 = glam_release!(_D_reached_28133, glam_args)
                                _count_28130 = glam_release!(_count_28130, glam_args)
                            end
                            _condition_28139 = glam_release!(_condition_28139, glam_args)
                            break
                        end
                        _condition_28139 = glam_release!(_condition_28139, glam_args)
                        __active_28145_in_alt_28186 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_alt_28186, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_1524287ccc3a4f62b25989fb685e444a(__active_28145_in_dense_28181, __D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_in_alt_28186)
                        __active_28145_in_dense_28181 = glam_release!(__active_28145_in_dense_28181, glam_args)
                        _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                        _D_bucket_prev_28106 = glam_release!(_D_bucket_prev_28106, glam_args)
                        if __active_28145_in_alt_28186[]
                            __active_28145_in_alt_28186 = glam_release!(__active_28145_in_alt_28186, glam_args)
                            _active_28145 = glam_release!(_active_28145, glam_args)
                            _active_28145 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_28145_alt_28178, 0), finch_size(__active_28145_alt_28178, 1), ))
                            (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_66323f6a26554800be462a1d29d63be8(__active_28145_alt_28178, __D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _active_28145, finch_size(__active_28145_alt_28178, 0), finch_size(__active_28145_alt_28178, 1))
                            __active_28145_alt_28178 = glam_release!(__active_28145_alt_28178, glam_args)
                        else
                            __active_28145_in_alt_28186 = glam_release!(__active_28145_in_alt_28186, glam_args)
                            __active_28145_alt_28178 = glam_release!(__active_28145_alt_28178, glam_args)
                        end
                        break
                    end
                    _condition_28139 = glam_release!(_condition_28139, glam_args)
                    _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                    _D_bucket_28105 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_28147 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_heavy_28136 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _remaining_28129 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_28140 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _condition_28140, _delta_28103, _start_28104, D, ) = kernel_3b9d1d8502444c5eaadf94b9e047bdbe(D, _lo_28131, _hi_28132, __D_bucket_28105_prev_28146, _G_H_28114, _bucket_28128, _start_28104, _delta_28103, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_L_28111, _active_28145, _D_bucket_28105, _active_28147, _D_reached_heavy_28136, _remaining_28129, _condition_28140, finch_size(D, 0), finch_size(D, 1), finch_size(__D_bucket_28105_prev_28146, 0), finch_size(__D_bucket_28105_prev_28146, 1), finch_size(_G_H_28114, 1), finch_size(_active_28147, 0), finch_size(_active_28147, 1), finch_size(_D_reached_heavy_28136, 0), finch_size(_D_reached_heavy_28136, 1))
                    _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                    _D_reached_heavy_28136 = glam_release!(_D_reached_heavy_28136, glam_args)
                    _hi_28132 = glam_release!(_hi_28132, glam_args)
                    _lo_28131 = glam_release!(_lo_28131, glam_args)
                    _remaining_28129 = glam_release!(_remaining_28129, glam_args)
                    while _condition_28140[]
                        _condition_28140 = glam_release!(_condition_28140, glam_args)
                        _lo_28131 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_28132 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_28105 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _count_28130 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_28139 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_aad77d98690d47ccb5dcdfb26a04558b(_start_28104, _bucket_28128, _delta_28103, D, __D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _lo_28131, _hi_28132, _D_bucket_28105, _count_28130, _condition_28139, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1))
                        _count_28130 = glam_release!(_count_28130, glam_args)
                        while _condition_28139[]
                            _condition_28139 = glam_release!(_condition_28139, glam_args)
                            _D_bucket_prev_28106 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), ))
                            _D_reached_28133 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), ))
                            _count_28130 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_28139 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_28179 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _init_arg_28180 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _D_bucket_prev_28106, _D_bucket_28105 = _D_bucket_28105, _D_bucket_prev_28106
                            (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _init_arg_28179, _init_arg_28180, _lo_28131, _start_28104, D, ) = kernel_cb302dc2acfc49138fc3f44894e15c3e(_D_bucket_28105, _G_L_28111, D, _lo_28131, _hi_28132, _active_28145, __D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _active_28147, _bucket_28128, _delta_28103, _start_28104, _D_bucket_prev_28106, _D_reached_28133, _count_28130, _condition_28139, _init_arg_28179, _init_arg_28180, finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), finch_size(_G_L_28111, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), finch_size(_D_reached_28133, 0), finch_size(_D_reached_28133, 1))
                            _D_reached_28133 = glam_release!(_D_reached_28133, glam_args)
                            _count_28130 = glam_release!(_count_28130, glam_args)
                            __active_28145_alt_28178 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_28179[]) * Int(_init_arg_28180[]))), Int(_init_arg_28180[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_28179[]) + 1)), zeros(Bool, Int(_init_arg_28179[]) * Int(_init_arg_28180[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_28179[])))
                            _init_arg_28179 = glam_release!(_init_arg_28179, glam_args)
                            _init_arg_28180 = glam_release!(_init_arg_28180, glam_args)
                            __active_28145_in_dense_28181 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_c8823fa1596645d691f7ac19944a8e5a(__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_in_dense_28181)
                            while _condition_28139[]
                                _condition_28139 = glam_release!(_condition_28139, glam_args)
                                _active_28145 = glam_release!(_active_28145, glam_args)
                                _active_28145 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                                _D_reached_28133 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                                _count_28130 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_28139 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_33195c7add1f40b29a1ec2e5777fcaae(_D_bucket_prev_28106, _D_bucket_28105, _G_L_28111, D, _lo_28131, _hi_28132, __D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _active_28147, _bucket_28128, _delta_28103, _start_28104, _active_28145, _D_reached_28133, _count_28130, _condition_28139, finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1), finch_size(_G_L_28111, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_28145, 0), finch_size(_active_28145, 1), finch_size(_D_reached_28133, 0), finch_size(_D_reached_28133, 1))
                                _D_reached_28133 = glam_release!(_D_reached_28133, glam_args)
                                _count_28130 = glam_release!(_count_28130, glam_args)
                                while _condition_28139[]
                                    _condition_28139 = glam_release!(_condition_28139, glam_args)
                                    if __active_28145_in_dense_28181[]
                                        __active_28145_in_dense_28181 = glam_release!(__active_28145_in_dense_28181, glam_args)
                                        _active_28145 = glam_release!(_active_28145, glam_args)
                                        _active_28145 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                                        __active_28145_nnz_28184 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                        __active_28145_use_dense_28182 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_28145_to_sparse_28183 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_to_sparse_28183, __active_28145_use_dense_28182, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_750a2022ba234da090634e8deecc4cef(_D_bucket_prev_28106, _D_bucket_28105, __D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _active_28145, __active_28145_nnz_28184, __active_28145_use_dense_28182, __active_28145_to_sparse_28183, finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), finch_size(_active_28145, 0), finch_size(_active_28145, 1))
                                        __active_28145_nnz_28184 = glam_release!(__active_28145_nnz_28184, glam_args)
                                        if __active_28145_to_sparse_28183[]
                                            __active_28145_to_sparse_28183 = glam_release!(__active_28145_to_sparse_28183, glam_args)
                                            __active_28145_alt_28178 = glam_release!(__active_28145_alt_28178, glam_args)
                                            __active_28145_alt_28178 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_28145, 0), finch_size(_active_28145, 1), ))
                                            (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_use_dense_28182, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_6cff15deebfa4bb9973a1e1f302d3444(_active_28145, __D_bucket_28105_prev_28146, __active_28145_use_dense_28182, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_alt_28178, finch_size(_active_28145, 0), finch_size(_active_28145, 1))
                                        else
                                            __active_28145_to_sparse_28183 = glam_release!(__active_28145_to_sparse_28183, glam_args)
                                        end
                                    else
                                        __active_28145_in_dense_28181 = glam_release!(__active_28145_in_dense_28181, glam_args)
                                        __active_28145_alt_28178 = glam_release!(__active_28145_alt_28178, glam_args)
                                        __active_28145_alt_28178 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1), ))
                                        (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_d858287f23a74e3a9a3ad3fcec414a14(_D_bucket_prev_28106, _D_bucket_28105, __D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_alt_28178, finch_size(_D_bucket_prev_28106, 0), finch_size(_D_bucket_prev_28106, 1))
                                        __active_28145_stored_28185 = glam_dimension_size(__active_28145_alt_28178, 1)
                                        __active_28145_use_dense_28182 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_use_dense_28182, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_10784377744a4c06b521fbfe209a247d(__active_28145_stored_28185, __active_28145_alt_28178, __D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_use_dense_28182)
                                        __active_28145_stored_28185 = glam_release!(__active_28145_stored_28185, glam_args)
                                        if __active_28145_use_dense_28182[]
                                            _active_28145 = glam_release!(_active_28145, glam_args)
                                            _active_28145 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_28145_alt_28178, 0), finch_size(__active_28145_alt_28178, 1), ))
                                            (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_use_dense_28182, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_19e3d72f7f0d4a5987ef05bd952aadf9(__active_28145_alt_28178, __D_bucket_28105_prev_28146, __active_28145_use_dense_28182, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _active_28145, finch_size(__active_28145_alt_28178, 0), finch_size(__active_28145_alt_28178, 1))
                                        end
                                    end
                                    __active_28145_in_dense_28181 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28145_use_dense_28182, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_36ea989ef30e46ad899e988db2e8e145(__active_28145_use_dense_28182, __D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_in_dense_28181)
                                    if __active_28145_use_dense_28182[]
                                        __active_28145_use_dense_28182 = glam_release!(__active_28145_use_dense_28182, glam_args)
                                        _D_reached_28133 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_28145, 0), finch_size(_G_L_28111, 1), ))
                                        (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_prev_28106, _D_reached_28133, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_7bcf83fe105b4503b282f9abc7c72edb(_active_28145, _D_bucket_28105, _D_bucket_prev_28106, _G_L_28111, __D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _D_reached_28133, finch_size(_active_28145, 0), finch_size(_active_28145, 1), finch_size(_G_L_28111, 1))
                                        _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                                    else
                                        __active_28145_use_dense_28182 = glam_release!(__active_28145_use_dense_28182, glam_args)
                                        _D_reached_28133 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_28145_alt_28178, 0), finch_size(_G_L_28111, 1), ))
                                        (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_prev_28106, _D_reached_28133, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_31b99304a83d449b877e4c23a15a6ec1(__active_28145_alt_28178, _D_bucket_28105, _D_bucket_prev_28106, _G_L_28111, __D_bucket_28105_prev_28146, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _D_reached_28133, finch_size(__active_28145_alt_28178, 0), finch_size(__active_28145_alt_28178, 1), finch_size(_G_L_28111, 1))
                                        _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                                    end
                                    _D_bucket_28105 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                    _count_28130 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    _condition_28139 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _D_bucket_prev_28106, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _condition_28139, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_2000922ad7e543539155b09a2ecc8463(D, _D_reached_28133, _lo_28131, _hi_28132, _D_bucket_prev_28106, __D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_dense_28181, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, _D_bucket_28105, _count_28130, _condition_28139, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_28133, 0), finch_size(_D_reached_28133, 1), finch_size(_D_bucket_28105, 0), finch_size(_D_bucket_28105, 1))
                                    _D_reached_28133 = glam_release!(_D_reached_28133, glam_args)
                                    _count_28130 = glam_release!(_count_28130, glam_args)
                                end
                                _condition_28139 = glam_release!(_condition_28139, glam_args)
                                break
                            end
                            _condition_28139 = glam_release!(_condition_28139, glam_args)
                            __active_28145_in_alt_28186 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28145_in_alt_28186, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_2ccd5aa00a9e45b7a917cd47821dd189(__active_28145_in_dense_28181, __D_bucket_28105_prev_28146, __active_28145_alt_28178, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, __active_28145_in_alt_28186)
                            __active_28145_in_dense_28181 = glam_release!(__active_28145_in_dense_28181, glam_args)
                            _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                            _D_bucket_prev_28106 = glam_release!(_D_bucket_prev_28106, glam_args)
                            if __active_28145_in_alt_28186[]
                                __active_28145_in_alt_28186 = glam_release!(__active_28145_in_alt_28186, glam_args)
                                _active_28145 = glam_release!(_active_28145, glam_args)
                                _active_28145 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_28145_alt_28178, 0), finch_size(__active_28145_alt_28178, 1), ))
                                (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, ) = kernel_323a995a25d94591af9df3e162b1316a(__active_28145_alt_28178, __D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28147, _bucket_28128, _delta_28103, _hi_28132, _lo_28131, _start_28104, D, _active_28145, finch_size(__active_28145_alt_28178, 0), finch_size(__active_28145_alt_28178, 1))
                                __active_28145_alt_28178 = glam_release!(__active_28145_alt_28178, glam_args)
                            else
                                __active_28145_in_alt_28186 = glam_release!(__active_28145_in_alt_28186, glam_args)
                                __active_28145_alt_28178 = glam_release!(__active_28145_alt_28178, glam_args)
                            end
                            break
                        end
                        _condition_28139 = glam_release!(_condition_28139, glam_args)
                        _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                        _D_bucket_28105 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, D, ) = kernel_5e3ec360fc2f4d9ca809df62581b5239(D, _lo_28131, _hi_28132, __D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, _D_bucket_28105, finch_size(D, 0), finch_size(D, 1))
                        _hi_28132 = glam_release!(_hi_28132, glam_args)
                        _lo_28131 = glam_release!(_lo_28131, glam_args)
                        if __active_28147_in_dense_28190[]
                            __active_28147_in_dense_28190 = glam_release!(__active_28147_in_dense_28190, glam_args)
                            _active_28147 = glam_release!(_active_28147, glam_args)
                            _active_28147 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_28105_prev_28146, 0), finch_size(__D_bucket_28105_prev_28146, 1), ))
                            __active_28147_nnz_28193 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __active_28147_use_dense_28191 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_28147_to_sparse_28192 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_to_sparse_28192, __active_28147_use_dense_28191, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, D, ) = kernel_e7d3d98720c44137b5119da9319a230e(__D_bucket_28105_prev_28146, _D_bucket_28105, __active_28147_alt_28187, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _start_28104, D, _active_28147, __active_28147_nnz_28193, __active_28147_use_dense_28191, __active_28147_to_sparse_28192, finch_size(__D_bucket_28105_prev_28146, 0), finch_size(__D_bucket_28105_prev_28146, 1), finch_size(_active_28147, 0), finch_size(_active_28147, 1))
                            __active_28147_nnz_28193 = glam_release!(__active_28147_nnz_28193, glam_args)
                            if __active_28147_to_sparse_28192[]
                                __active_28147_to_sparse_28192 = glam_release!(__active_28147_to_sparse_28192, glam_args)
                                __active_28147_alt_28187 = glam_release!(__active_28147_alt_28187, glam_args)
                                __active_28147_alt_28187 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_28147, 0), finch_size(_active_28147, 1), ))
                                (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_use_dense_28191, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, D, ) = kernel_8a14026223ff48cebe16be62feef8092(_active_28147, __D_bucket_28105_prev_28146, __active_28147_use_dense_28191, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _start_28104, D, __active_28147_alt_28187, finch_size(_active_28147, 0), finch_size(_active_28147, 1))
                            else
                                __active_28147_to_sparse_28192 = glam_release!(__active_28147_to_sparse_28192, glam_args)
                            end
                        else
                            __active_28147_in_dense_28190 = glam_release!(__active_28147_in_dense_28190, glam_args)
                            __active_28147_alt_28187 = glam_release!(__active_28147_alt_28187, glam_args)
                            __active_28147_alt_28187 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_28105_prev_28146, 0), finch_size(__D_bucket_28105_prev_28146, 1), ))
                            (__D_bucket_28105_prev_28146, __active_28147_alt_28187, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, D, ) = kernel_a7333d81645e491ca2157d665bf3abef(__D_bucket_28105_prev_28146, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, D, __active_28147_alt_28187, finch_size(__D_bucket_28105_prev_28146, 0), finch_size(__D_bucket_28105_prev_28146, 1))
                            __active_28147_stored_28194 = glam_dimension_size(__active_28147_alt_28187, 1)
                            __active_28147_use_dense_28191 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_use_dense_28191, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, D, ) = kernel_350ce99d991e445883d5054d82fc367b(__active_28147_stored_28194, __active_28147_alt_28187, __D_bucket_28105_prev_28146, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, D, __active_28147_use_dense_28191)
                            __active_28147_stored_28194 = glam_release!(__active_28147_stored_28194, glam_args)
                            if __active_28147_use_dense_28191[]
                                _active_28147 = glam_release!(_active_28147, glam_args)
                                _active_28147 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_28147_alt_28187, 0), finch_size(__active_28147_alt_28187, 1), ))
                                (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_use_dense_28191, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, D, ) = kernel_7f8de48ea4fd43e5abf50201f4985542(__active_28147_alt_28187, __D_bucket_28105_prev_28146, __active_28147_use_dense_28191, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _start_28104, D, _active_28147, finch_size(__active_28147_alt_28187, 0), finch_size(__active_28147_alt_28187, 1))
                            end
                        end
                        __active_28147_in_dense_28190 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, __active_28147_use_dense_28191, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, D, ) = kernel_56244a1f70fc45a6aeb8295358c2796f(__active_28147_use_dense_28191, __D_bucket_28105_prev_28146, __active_28147_alt_28187, _D_bucket_28105, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, D, __active_28147_in_dense_28190)
                        if __active_28147_use_dense_28191[]
                            __active_28147_use_dense_28191 = glam_release!(__active_28147_use_dense_28191, glam_args)
                            _D_reached_heavy_28136 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_28147, 0), finch_size(_G_H_28114, 1), ))
                            (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_reached_heavy_28136, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, D, ) = kernel_917e8334101f4f11bf31b64d14efebcf(_active_28147, _D_bucket_28105, __D_bucket_28105_prev_28146, _G_H_28114, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_L_28111, _active_28145, _bucket_28128, _delta_28103, _start_28104, D, _D_reached_heavy_28136, finch_size(_active_28147, 0), finch_size(_active_28147, 1), finch_size(_G_H_28114, 1))
                            _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                        else
                            __active_28147_use_dense_28191 = glam_release!(__active_28147_use_dense_28191, glam_args)
                            _D_reached_heavy_28136 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_28147_alt_28187, 0), finch_size(_G_H_28114, 1), ))
                            (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _D_reached_heavy_28136, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, D, ) = kernel_c18dc2d46e3e4817984863716db5e38c(__active_28147_alt_28187, _D_bucket_28105, __D_bucket_28105_prev_28146, _G_H_28114, __active_28147_in_dense_28190, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _delta_28103, _start_28104, D, _D_reached_heavy_28136, finch_size(__active_28147_alt_28187, 0), finch_size(__active_28147_alt_28187, 1), finch_size(_G_H_28114, 1))
                            _D_bucket_28105 = glam_release!(_D_bucket_28105, glam_args)
                        end
                        _remaining_28129 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_28140 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _bucket_28128, _condition_28140, _delta_28103, _start_28104, D, ) = kernel_ea393db4d6314c389e564500ebe56d3b(D, _D_reached_heavy_28136, _bucket_28128, _start_28104, _delta_28103, __D_bucket_28105_prev_28146, __active_28147_alt_28187, __active_28147_in_dense_28190, _G_H_28114, _G_L_28111, _active_28145, _active_28147, _remaining_28129, _condition_28140, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_28136, 0), finch_size(_D_reached_heavy_28136, 1))
                        _D_reached_heavy_28136 = glam_release!(_D_reached_heavy_28136, glam_args)
                        _remaining_28129 = glam_release!(_remaining_28129, glam_args)
                    end
                    _condition_28140 = glam_release!(_condition_28140, glam_args)
                    break
                end
                _condition_28140 = glam_release!(_condition_28140, glam_args)
                __active_28147_in_alt_28195 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_28147_in_alt_28195, D, ) = kernel_97c80fee1c804db0a2e0797c62e5075b(__active_28147_in_dense_28190, D, __active_28147_in_alt_28195)
                __D_bucket_28105_prev_28146 = glam_release!(__D_bucket_28105_prev_28146, glam_args)
                __active_28147_alt_28187 = glam_release!(__active_28147_alt_28187, glam_args)
                __active_28147_in_dense_28190 = glam_release!(__active_28147_in_dense_28190, glam_args)
                _G_H_28114 = glam_release!(_G_H_28114, glam_args)
                _G_L_28111 = glam_release!(_G_L_28111, glam_args)
                _active_28145 = glam_release!(_active_28145, glam_args)
                _active_28147 = glam_release!(_active_28147, glam_args)
                _bucket_28128 = glam_release!(_bucket_28128, glam_args)
                _delta_28103 = glam_release!(_delta_28103, glam_args)
                _start_28104 = glam_release!(_start_28104, glam_args)
                if __active_28147_in_alt_28195[]
                    __active_28147_in_alt_28195 = glam_release!(__active_28147_in_alt_28195, glam_args)
                else
                    __active_28147_in_alt_28195 = glam_release!(__active_28147_in_alt_28195, glam_args)
                end
                break
            end
            _condition_28140 = glam_release!(_condition_28140, glam_args)
            _G_H_28114 = glam_release!(_G_H_28114, glam_args)
            _G_L_28111 = glam_release!(_G_L_28111, glam_args)
            _bucket_28128 = glam_release!(_bucket_28128, glam_args)
            _delta_28103 = glam_release!(_delta_28103, glam_args)
            _start_28104 = glam_release!(_start_28104, glam_args)
        end
    else
        _condition_28143 = glam_release!(_condition_28143, glam_args)
        _changed_28261 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_28261, D, G, ) = kernel_a8c3b0cec6a84b11bca8c0c27e0e23b4(D, G, _changed_28261)
        while _changed_28261[]
            _changed_28261 = glam_release!(_changed_28261, glam_args)
            _D_prev_28148 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_28158 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_28159 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_D_prev_28148, _init_arg_28158, _init_arg_28159, D, G, ) = kernel_6162c197be454b6aa37569f8f6e1773e(D, G, _D_prev_28148, _init_arg_28158, _init_arg_28159, finch_size(D, 0), finch_size(D, 1))
            _active_28149 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_28158[]) * Int(_init_arg_28159[]))), Int(_init_arg_28159[])), Int(_init_arg_28158[])))
            _init_arg_28158 = glam_release!(_init_arg_28158, glam_args)
            _init_arg_28159 = glam_release!(_init_arg_28159, glam_args)
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_28197 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_28198 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_D_prev_28148, _init_arg_28197, _init_arg_28198, D, G, ) = kernel_db1c63e66d60440cbb12ca8db0ef08f4(D, G, _active_28149, _D_prev_28148, D_new, _init_arg_28197, _init_arg_28198, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _active_28149 = glam_release!(_active_28149, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_28149_alt_28196 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_28197[]) * Int(_init_arg_28198[]))), Int(_init_arg_28198[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_28197[]) + 1)), zeros(Bool, Int(_init_arg_28197[]) * Int(_init_arg_28198[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_28197[])))
            _init_arg_28197 = glam_release!(_init_arg_28197, glam_args)
            _init_arg_28198 = glam_release!(_init_arg_28198, glam_args)
            __active_28149_in_dense_28199 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_28252 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _changed_28252, D, G, ) = kernel_ed7f9dea50e24c7182e86ec0445e14a3(__active_28149_alt_28196, _D_prev_28148, D, G, __active_28149_in_dense_28199, _changed_28252)
            while _changed_28252[]
                _changed_28252 = glam_release!(_changed_28252, glam_args)
                _active_28149 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_28148, 0), finch_size(_D_prev_28148, 1), ))
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_28148, 0), finch_size(_D_prev_28148, 1), ))
                (__active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _active_28149, D, G, ) = kernel_9812ed6af2f448b286eeddc5a16c866e(_D_prev_28148, D, G, __active_28149_alt_28196, __active_28149_in_dense_28199, _active_28149, D_new, finch_size(_D_prev_28148, 0), finch_size(_D_prev_28148, 1), finch_size(G, 1), finch_size(_active_28149, 0), finch_size(_active_28149, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                D_new = glam_release!(D_new, glam_args)
                _G_T_28230 = glam_transpose(G, (1, 0,))
                _G_stored_28232 = glam_dimension_size(G, 1)
                __G_T_28230_stored_28231 = glam_dimension_size(_G_T_28230, 1)
                __G_T_28236_stored_28238 = glam_dimension_size(_G_T_28230, 1)
                _changed_28243 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, _changed_28243, D, G, ) = kernel_7e803d7d7eb541e999c93567f35289b1(__G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, G, _changed_28243)
                while _changed_28243[]
                    _changed_28243 = glam_release!(_changed_28243, glam_args)
                    __D_prev_28148_prev_28244 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_28148, 0), finch_size(_D_prev_28148, 1), ))
                    (__D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, G, ) = kernel_201cb1674faa4b4f8589371ad1c082d3(_D_prev_28148, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _G_T_28230, _G_stored_28232, _active_28149, D, G, __D_prev_28148_prev_28244, finch_size(_D_prev_28148, 0), finch_size(_D_prev_28148, 1))
                    if __active_28149_in_dense_28199[]
                        __active_28149_in_dense_28199 = glam_release!(__active_28149_in_dense_28199, glam_args)
                        _active_28149 = glam_release!(_active_28149, glam_args)
                        _active_28149 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_28148, 0), finch_size(_D_prev_28148, 1), ))
                        __active_28149_nnz_28202 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __active_28149_use_dense_28200 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_28149_to_sparse_28201 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_to_sparse_28201, __active_28149_use_dense_28200, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, G, ) = kernel_8df250f32ce548dfb35097b081f27d83(_D_prev_28148, D, __D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, _G_T_28230, _G_stored_28232, G, _active_28149, __active_28149_nnz_28202, __active_28149_use_dense_28200, __active_28149_to_sparse_28201, finch_size(_D_prev_28148, 0), finch_size(_D_prev_28148, 1), finch_size(_active_28149, 0), finch_size(_active_28149, 1))
                        __active_28149_nnz_28202 = glam_release!(__active_28149_nnz_28202, glam_args)
                        if __active_28149_to_sparse_28201[]
                            __active_28149_to_sparse_28201 = glam_release!(__active_28149_to_sparse_28201, glam_args)
                            __active_28149_alt_28196 = glam_release!(__active_28149_alt_28196, glam_args)
                            __active_28149_alt_28196 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_28149, 0), finch_size(_active_28149, 1), ))
                            (__D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_use_dense_28200, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, G, ) = kernel_fdd0da034f24414aa0e91f9c5b945d3f(_active_28149, __D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_use_dense_28200, _D_prev_28148, _G_T_28230, _G_stored_28232, D, G, __active_28149_alt_28196, finch_size(_active_28149, 0), finch_size(_active_28149, 1))
                        else
                            __active_28149_to_sparse_28201 = glam_release!(__active_28149_to_sparse_28201, glam_args)
                        end
                    else
                        __active_28149_in_dense_28199 = glam_release!(__active_28149_in_dense_28199, glam_args)
                        __active_28149_alt_28196 = glam_release!(__active_28149_alt_28196, glam_args)
                        __active_28149_alt_28196 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_28148, 0), finch_size(_D_prev_28148, 1), ))
                        (__D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, G, ) = kernel_4deedf8d47cd42f096c2f7dcff7545a4(_D_prev_28148, D, __D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, _G_T_28230, _G_stored_28232, _active_28149, G, __active_28149_alt_28196, finch_size(_D_prev_28148, 0), finch_size(_D_prev_28148, 1))
                        __active_28149_stored_28203 = glam_dimension_size(__active_28149_alt_28196, 1)
                        __active_28149_use_dense_28200 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_use_dense_28200, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, G, ) = kernel_a091778a281b4d53bade26ba1eeb8ed3(__active_28149_stored_28203, __active_28149_alt_28196, __D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, G, __active_28149_use_dense_28200)
                        __active_28149_stored_28203 = glam_release!(__active_28149_stored_28203, glam_args)
                        if __active_28149_use_dense_28200[]
                            _active_28149 = glam_release!(_active_28149, glam_args)
                            _active_28149 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_28149_alt_28196, 0), finch_size(__active_28149_alt_28196, 1), ))
                            (__D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_use_dense_28200, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, G, ) = kernel_1c585c463fe2419c97a9fe83272e594d(__active_28149_alt_28196, __D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_use_dense_28200, _D_prev_28148, _G_T_28230, _G_stored_28232, D, G, _active_28149, finch_size(__active_28149_alt_28196, 0), finch_size(__active_28149_alt_28196, 1))
                        end
                    end
                    __active_28149_in_dense_28199 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, __active_28149_use_dense_28200, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, G, ) = kernel_f2b6d0cc7398404fbeb4e81f37fad850(__active_28149_use_dense_28200, __D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, G, __active_28149_in_dense_28199)
                    if __active_28149_use_dense_28200[]
                        __active_28149_use_dense_28200 = glam_release!(__active_28149_use_dense_28200, glam_args)
                        _push_pull_cost_28233 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_28234 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_28235 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, _push_pull_condition_28235, D, G, ) = kernel_44355ffc322e452bb36d22e2d778f23a(_active_28149, D, _D_prev_28148, _G_T_28230, __G_T_28230_stored_28231, G, _G_stored_28232, __D_prev_28148_prev_28244, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _push_pull_cost_28233, _push_pull_cost_28234, _push_pull_condition_28235, finch_size(_active_28149, 0), finch_size(_active_28149, 1))
                        _push_pull_cost_28233 = glam_release!(_push_pull_cost_28233, glam_args)
                        _push_pull_cost_28234 = glam_release!(_push_pull_cost_28234, glam_args)
                        if _push_pull_condition_28235[]
                            _push_pull_condition_28235 = glam_release!(_push_pull_condition_28235, glam_args)
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_28149, 0), finch_size(_G_T_28230, 0), ))
                            _short_circuit_33405 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, D_new, G, ) = kernel_42fdab6bd1b8471281ef9340721fb8a9(_active_28149, _G_T_28230, __D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _G_stored_28232, D, G, D_new, _short_circuit_33405, finch_size(_active_28149, 0), finch_size(_active_28149, 1), finch_size(_G_T_28230, 0))
                            _short_circuit_33405 = glam_release!(_short_circuit_33405, glam_args)
                        else
                            _push_pull_condition_28235 = glam_release!(_push_pull_condition_28235, glam_args)
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_28149, 0), finch_size(G, 1), ))
                            (__D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, D_new, G, ) = kernel_9e7be64d89ed406ebcb5128fc024993e(_active_28149, G, __D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _G_T_28230, _G_stored_28232, D, D_new, finch_size(_active_28149, 0), finch_size(_active_28149, 1), finch_size(G, 1))
                        end
                    else
                        __active_28149_use_dense_28200 = glam_release!(__active_28149_use_dense_28200, glam_args)
                        (__D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, G, ) = kernel_110e5a9f99804ff3bec72a98edd49967(__active_28149_alt_28196, D, _D_prev_28148, __D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_in_dense_28199, _G_T_28230, _G_stored_28232, _active_28149, G, finch_size(__active_28149_alt_28196, 0), finch_size(__active_28149_alt_28196, 1))
                        ___active_28149_alt_28196_stored_28237 = glam_dimension_size(__active_28149_alt_28196, 1)
                        _push_pull_cost_28240 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_28241 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_28242 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, _push_pull_condition_28242, D, G, ) = kernel_b0c275ea2b11489db2ace9914f5de04d(__active_28149_alt_28196, _G_T_28230, ___active_28149_alt_28196_stored_28237, __G_T_28236_stored_28238, G, _G_stored_28232, __D_prev_28148_prev_28244, __G_T_28230_stored_28231, __active_28149_in_dense_28199, _D_prev_28148, _active_28149, D, _push_pull_cost_28240, _push_pull_cost_28241, _push_pull_condition_28242)
                        ___active_28149_alt_28196_stored_28237 = glam_release!(___active_28149_alt_28196_stored_28237, glam_args)
                        _push_pull_cost_28240 = glam_release!(_push_pull_cost_28240, glam_args)
                        _push_pull_cost_28241 = glam_release!(_push_pull_cost_28241, glam_args)
                        if _push_pull_condition_28242[]
                            _push_pull_condition_28242 = glam_release!(_push_pull_condition_28242, glam_args)
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_28149_alt_28196, 0), finch_size(_G_T_28230, 0), ))
                            _short_circuit_33538 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, D_new, G, ) = kernel_c3711cb0a66c462ab0e4f0d3bfe57e3d(__active_28149_alt_28196, _G_T_28230, __D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_in_dense_28199, _D_prev_28148, _G_stored_28232, _active_28149, D, G, D_new, _short_circuit_33538, finch_size(__active_28149_alt_28196, 0), finch_size(__active_28149_alt_28196, 1), finch_size(_G_T_28230, 0))
                            _short_circuit_33538 = glam_release!(_short_circuit_33538, glam_args)
                        else
                            _push_pull_condition_28242 = glam_release!(_push_pull_condition_28242, glam_args)
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_28149_alt_28196, 0), finch_size(G, 1), ))
                            (__D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, D_new, G, ) = kernel_496bc987ecad449bb8968e983d673e73(__active_28149_alt_28196, G, __D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_in_dense_28199, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, D, D_new, finch_size(__active_28149_alt_28196, 0), finch_size(__active_28149_alt_28196, 1), finch_size(G, 1))
                        end
                    end
                    __D_prev_28148_changed_28247 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_28251 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_28243 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _D_prev_28148, _G_T_28230, _G_stored_28232, _active_28149, _changed_28243, D, G, ) = kernel_2a2ad7693bc94a77b64aa0ed5306b23d(D, D_new, _D_prev_28148, __D_prev_28148_prev_28244, __G_T_28230_stored_28231, __G_T_28236_stored_28238, __active_28149_alt_28196, __active_28149_in_dense_28199, _G_T_28230, _G_stored_28232, _active_28149, G, __D_prev_28148_changed_28247, _D_changed_28251, _changed_28243, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_28148, 0), finch_size(_D_prev_28148, 1))
                    __D_prev_28148_changed_28247 = glam_release!(__D_prev_28148_changed_28247, glam_args)
                    __D_prev_28148_prev_28244 = glam_release!(__D_prev_28148_prev_28244, glam_args)
                    _D_changed_28251 = glam_release!(_D_changed_28251, glam_args)
                    D_new = glam_release!(D_new, glam_args)
                end
                _changed_28243 = glam_release!(_changed_28243, glam_args)
                break
            end
            _changed_28252 = glam_release!(_changed_28252, glam_args)
            __active_28149_in_alt_28204 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_28149_in_alt_28204, D, ) = kernel_97c80fee1c804db0a2e0797c62e5075b(__active_28149_in_dense_28199, D, __active_28149_in_alt_28204)
            __active_28149_alt_28196 = glam_release!(__active_28149_alt_28196, glam_args)
            __active_28149_in_dense_28199 = glam_release!(__active_28149_in_dense_28199, glam_args)
            _D_prev_28148 = glam_release!(_D_prev_28148, glam_args)
            _active_28149 = glam_release!(_active_28149, glam_args)
            if __active_28149_in_alt_28204[]
                __active_28149_in_alt_28204 = glam_release!(__active_28149_in_alt_28204, glam_args)
            else
                __active_28149_in_alt_28204 = glam_release!(__active_28149_in_alt_28204, glam_args)
            end
            break
        end
        _changed_28261 = glam_release!(_changed_28261, glam_args)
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
