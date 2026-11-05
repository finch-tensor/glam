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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22854 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###active#22897_alt#22935_stored#22975, ##active#22897_nnz#22940, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, #init_arg#22854, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_e489c970a3494251a658c76794d8d840(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v0,v12
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #ok#22890 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#22891 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#22897_alt#22935_stored#22975, ##active#22897_nnz#22940, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, #condition#22891, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_a1cba1af5f634eb6af4775280305d2e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v14 .= true
        for v19 = 1:v17
            for v20 = 1:v18
                v14[] &= (0 <= v2[v20,v19])
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v14[]
        return v3,v4,v5,v6,v7,v15,v8,v9,v10,v11,v12,v13,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#22860 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#22856, #init_arg#22860, #start#22857, D, G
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#22868 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#22889 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#22858, #condition#22889, #delta#22856, #start#22857, D, G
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
# arguments: #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#22870 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22877 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22898 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#22869, #condition#22877, #delta#22856, #init_arg#22898, #start#22857, D, G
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
# arguments: #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#22871 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22876 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, #D_bucket#22858, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #condition#22876, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_8b486eafa5954a37b69046bb27f80c40(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v23)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v14 .= Inf
        for v24 = 1:v17
            v14[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v24] >= v12[]),(v3[v24] < v13[])),v3[v24],Inf)
        end
        v15 .= 0
        for v25 = 1:v23
            v15[] += !isequal(v14[v25],Inf)
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v4,v5,v6,v7,v14,v8,v9,v10,v1,v16,v2,v13,v12,v0,v3,v11
    end
end)

# block kernel 6
# arguments: #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#22946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22947 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22948 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, #D_bucket#22858, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #push_pull_condition#22948, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
    Finch.@finch_kernel function kernel_5c88432274934abab786e3a6a45fa6dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= Inf
        for v27 = 1:v19
            v15[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= (max(finch_size(v1,0),1) * max(min(finch_size(v0,0),v2[]),1))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v3,0)),1) * max(v4[],1))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v2,v5,v6,v7,v0,v15,v1,v4,v8,v9,v10,v11,v12,v18,v13,v14,v3
    end
end)

# block kernel 7
# arguments: #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22874 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#23399 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, #D_bucket_prev#22859, #D_reached#22874, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_7cf5514445c343648d28faffbebfe0c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= Inf
        for v27 = 1:v19
            v17 .= Inf
            for v28 = 1:v18
                v17[] <<min>>= (v0[v28] + v1[v28,v27])
            end
            if !isequal(v17[],Inf)
                v16[v27] <<min>>= v17[]
            end
        end
        return v2,v3,v4,v5,v6,v16,v1,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 8
# arguments: #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22874 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, #D_bucket_prev#22859, #D_reached#22874, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_33f4e5db74e24c898d153aa927950313(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v16 .= Inf
        for v26 = 1:v17
            if !isequal(v0[v26],Inf)
                for v27 = 1:v19
                    if !isequal((v0[v26] + v1[v27,v26]),Inf)
                        v16[v27] <<min>>= (v0[v26] + v1[v27,v26])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1
    end
end)

# block kernel 9
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22874 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#22871 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22876 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22904 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, #D_bucket#22858, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #condition#22876, #delta#22856, #hi#22873, #init_arg#22904, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = 1
        v21 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_c07d3ac7e3874c638dc652d309b9d76f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v28)
        for v29 = 1:v21
            v0[v29] <<min>>= v1[v29]
        end
        v16 .= Inf
        for v30 = 1:v20
            v16[v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v30] >= v2[]),(v0[v30] < v3[])),v0[v30],Inf)
        end
        v17 .= 0
        for v31 = 1:v28
            v17[] += !isequal(v16[v31],v4[v31])
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        v19 .= 0
        v19[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        return v6,v7,v8,v9,v16,v4,v10,v11,v5,v12,v18,v13,v3,v19,v2,v14,v0,v15
    end
end)

# block kernel 10
# arguments: ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22876 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_dense#22905, #D_bucket#22858, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #condition#22876, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e8ff31573d0b48118e7c889ee2c4110f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 11
# arguments: #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#22952 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22953 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22954 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_dense#22905, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #push_pull_condition#22954, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_ccd7cfb75cce4c94b557be11337dbae1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v29)
        v17 .= Inf
        for v30 = 1:v21
            v17[v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v30],v1[v30]),v1[v30],Inf)
        end
        for v31 = 1:v29
            if !isequal(v17[v31],Inf)
                v0[v31] := v1[v31]
            end
        end
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(finch_size(v2,0),1) * max(min(finch_size(v17,0),v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v17,0),finch_size(v4,0)),1) * max(v5[],1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v3,v7,v8,v9,v10,v0,v2,v5,v17,v11,v12,v13,v14,v20,v15,v16,v4
    end
end)

# block kernel 12
# arguments: #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22874 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#23681 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_dense#22905, #D_bucket_prev#22859, #D_reached#22874, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.ShortCircuitScalar{Inf, Float64}()
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_f74eea5f06cf4001844b38097c88663d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= Inf
        for v28 = 1:v20
            v18 .= Inf
            for v29 = 1:v19
                v18[] <<min>>= (v0[v29] + v1[v29,v28])
            end
            if !isequal(v18[],Inf)
                v17[v28] <<min>>= v18[]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v17,v1,v9,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 13
# arguments: #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22874 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_dense#22905, #D_bucket_prev#22859, #D_reached#22874, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_01b90febe4a0427ea21f65af3850c552(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v17 .= Inf
        for v27 = 1:v18
            if !isequal(v0[v27],Inf)
                for v28 = 1:v20
                    if !isequal((v0[v27] + v1[v28,v27]),Inf)
                        v17[v28] <<min>>= (v0[v27] + v1[v28,v27])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v17,v9,v10,v0,v11,v12,v13,v14,v15,v16,v1
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22874 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#22871 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22876 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_dense#22905, #D_bucket#22858, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #condition#22876, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v22 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_f2da0bb343c14afc9a30ec23c10343a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v30)
        for v31 = 1:v22
            v0[v31] <<min>>= v1[v31]
        end
        v18 .= Inf
        for v32 = 1:v21
            v18[v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v32] >= v2[]),(v0[v32] < v3[])),v0[v32],Inf)
        end
        v19 .= 0
        for v33 = 1:v30
            v19[] += !isequal(v18[v33],v4[v33])
        end
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v19[] > 0)
        return v5,v6,v7,v8,v9,v10,v18,v4,v11,v12,v13,v14,v20,v15,v3,v2,v16,v0,v17
    end
end)

# block kernel 15
# arguments: #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22892_nnz#22908 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22892_use_dense#22906 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22892_to_sparse#22907 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_to_sparse#22907, ##active#22892_use_dense#22906, #D_bucket#22858, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_fa334a6b2cf14c76a6e9c657b185b9c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v28)
        v16 .= Inf
        for v29 = 1:v20
            v16[v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v29],v1[v29]),v1[v29],Inf)
        end
        v17 .= 0
        for v30 = 1:v28
            v17[] += !isequal(v16[v30],Inf)
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > (0.1 * finch_size(v16,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v19,v18,v1,v0,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 16
# arguments: #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_use_dense#22906 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_use_dense#22906, #D_bucket#22858, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_34218d2b89d84a89b393b55bf5ae0f69(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= Inf
        for v27 = 1:v18
            if !isequal(v0[v27],Inf)
                v17[v27] <<Finch.initwrite(Inf)>>= v0[v27]
            end
        end
        return v1,v2,v3,v4,v17,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 17
# arguments: #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, #D_bucket#22858, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_7ffebba4048e4b0ba28b81a46023f928(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v26 = 1:v17
            if !isequal(ifelse(!isequal(v0[v26],v1[v26]),v1[v26],Inf),Inf)
                v16[v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v26],v1[v26]),v1[v26],Inf)
            end
        end
        return v2,v3,v4,v5,v16,v1,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 18
# arguments: ##active#22892_stored#22909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22892_use_dense#22906 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_use_dense#22906, #D_bucket#22858, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f20d8132d9c74b80999ba01b2df579fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v1,v18,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 19
# arguments: ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_use_dense#22906 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_use_dense#22906, #D_bucket#22858, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = 1
    Finch.@finch_kernel function kernel_aba8e2a2e451485dace0333ec8fbbe44(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= Inf
        for v27 = 1:v18
            v17[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        return v1,v2,v3,v4,v0,v5,v6,v7,v8,v9,v17,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 20
# arguments: ##active#22892_use_dense#22906 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_dense#22905, ##active#22892_use_dense#22906, #D_bucket#22858, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4e56235bcbc5412abe86c5c62cdd7271(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v18,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 21
# arguments: #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#22958 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22959 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22960 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_dense#22905, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #push_pull_condition#22960, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
    Finch.@finch_kernel function kernel_8b918cc2b35342ec887952c91cec660d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            if !isequal(v0[v30],Inf)
                v2[v30] := v1[v30]
            end
        end
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(finch_size(v3,0),1) * max(min(finch_size(v0,0),v4[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v5,0)),1) * max(v6[],1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v7,v8,v4,v9,v10,v11,v2,v3,v6,v0,v12,v13,v14,v15,v20,v16,v17,v5
    end
end)

# block kernel 22
# arguments: #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22874 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#24267 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_dense#22905, #D_bucket_prev#22859, #D_reached#22874, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
# reuses kernel_f74eea5f06cf4001844b38097c88663d

# block kernel 23
# arguments: #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22874 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_dense#22905, #D_bucket_prev#22859, #D_reached#22874, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
# reuses kernel_01b90febe4a0427ea21f65af3850c552

# block kernel 24
# arguments: ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_dense#22905, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
    Finch.@finch_kernel function kernel_483f6d67ef234acc80a3ee99dec4dfa8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v27 = 1:v18
            if !isequal(v0[v27],Inf)
                v2[v27] := v1[v27]
            end
        end
        return v3,v4,v5,v6,v0,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 25
# arguments: #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#22892_alt#22903_stored#22962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#22965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22967 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_dense#22905, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #push_pull_condition#22967, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2bb8b626e7cc4fbf8f605db5eb5ccb94(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v5,v6,v7,v2,v8,v9,v10,v0,v4,v11,v12,v13,v14,v15,v20,v16,v17,v3
    end
end)

# block kernel 26
# arguments: ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22874 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#24414 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_dense#22905, #D_bucket_prev#22859, #D_reached#22874, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.ShortCircuitScalar{Inf, Float64}()
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_d8e5702d0f6245cb9eb00a41508de5b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= Inf
        for v28 = 1:v20
            v18 .= Inf
            for v29 = 1:v19
                v18[] <<min>>= (v0[Finch.follow(v29)] + v1[v29,v28])
            end
            if !isequal(v18[],Inf)
                v17[v28] <<min>>= v18[]
            end
        end
        return v2,v3,v4,v5,v0,v6,v7,v17,v1,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 27
# arguments: ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22874 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_dense#22905, #D_bucket_prev#22859, #D_reached#22874, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_aab65920ca1a4ae8bf0305534b7fa5b7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v17 .= Inf
        for v27 = 1:v18
            if !isequal(v0[v27],Inf)
                for v28 = 1:v20
                    if !isequal((v0[v27] + v1[v28,v27]),Inf)
                        v17[v28] <<min>>= (v0[v27] + v1[v28,v27])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v0,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1
    end
end)

# block kernel 28
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22874 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#22872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#22871 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22876 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_dense#22905, #D_bucket#22858, #D_bucket_prev#22859, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #condition#22876, #delta#22856, #hi#22873, #lo#22872, #start#22857, D, G
# reuses kernel_f2da0bb343c14afc9a30ec23c10343a8

# block kernel 29
# arguments: ##active#22892_in_dense#22905 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22892_in_alt#22910 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, ##active#22892_alt#22903, ##active#22892_in_alt#22910, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_18631fe04aff41afa37f928a6f90fbf1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 30
# arguments: ##active#22892_alt#22903 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #delta#22856, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_1de406128f934a81b08fe0c6280501b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v20 = 1:v13
            v12[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        return v1,v2,v3,v4,v5,v6,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 31
# arguments: #bucket#22869 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22943_stored#22944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22949_stored#22950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22955_stored#22956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22961_stored#22963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22943 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22892 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#22870 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22877 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22943_stored#22944, ##G_T#22949_stored#22950, ##G_T#22955_stored#22956, ##G_T#22961_stored#22963, #G_T#22943, #G_stored#22945, #active#22892, #bucket#22869, #condition#22877, #delta#22856, #start#22857, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
    Finch.@finch_kernel function kernel_7abbf5dc968d47b086914ce400a88785(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v0[] += 1
        v12 .= 0
        for v20 = 1:v14
            v12[] += Finch.and((v1[v20] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v20],Inf))
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v0,v13,v3,v2,v1,v11
    end
end)

# block kernel 32
# arguments: #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#22879 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22888 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#22865, #G_L#22862, #bucket#22878, #condition#22888, #delta#22856, #start#22857, D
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

# block kernel 33
# arguments: #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#22880 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#22858, #G_H#22865, #G_L#22862, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 34
# arguments: #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#22900 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #bucket#22878, #delta#22856, #hi#22882, #init_arg#22900, #lo#22881, #start#22857, D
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

# block kernel 35
# arguments: #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#22880 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22912 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #init_arg#22912, #lo#22881, #start#22857, D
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

# block kernel 36
# arguments: ##active#22893_alt#22911 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22913 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22893_alt#22911, ##active#22893_in_dense#22913, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 37
# arguments: #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22893_alt#22911 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22913 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#22880 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22893_alt#22911, ##active#22893_in_dense#22913, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 38
# arguments: #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22911 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_nnz#22916 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22893_use_dense#22914 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22893_to_sparse#22915 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22893_alt#22911, ##active#22893_to_sparse#22915, ##active#22893_use_dense#22914, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 39
# arguments: #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_use_dense#22914 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22911 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#22893_alt#22911, ##active#22893_use_dense#22914, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 40
# arguments: #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22911 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#22893_alt#22911, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 41
# arguments: ##active#22893_stored#22917 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22893_alt#22911 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_use_dense#22914 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22893_alt#22911, ##active#22893_use_dense#22914, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 42
# arguments: ##active#22893_alt#22911 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22893_use_dense#22914 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#22893_alt#22911, ##active#22893_use_dense#22914, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 43
# arguments: ##active#22893_use_dense#22914 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22893_alt#22911 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22913 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22893_alt#22911, ##active#22893_in_dense#22913, ##active#22893_use_dense#22914, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 44
# arguments: #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22893_alt#22911 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22913 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#22893_alt#22911, ##active#22893_in_dense#22913, #D_bucket_prev#22859, #D_reached#22883, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 45
# arguments: ##active#22893_alt#22911 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22893_in_dense#22913 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#22893_alt#22911, ##active#22893_in_dense#22913, #D_bucket_prev#22859, #D_reached#22883, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 46
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22911 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22913 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#22880 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22893_alt#22911, ##active#22893_in_dense#22913, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 47
# arguments: ##active#22893_in_dense#22913 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_alt#22918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22893_in_alt#22918, #G_H#22865, #G_L#22862, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 48
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#22901 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#22858_prev#22894, #D_bucket#22858, #G_H#22865, #G_L#22862, #bucket#22878, #delta#22856, #init_arg#22901, #start#22857, D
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

# block kernel 49
# arguments: #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#22885 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#22879 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22888 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22899 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#22858_prev#22894, #G_H#22865, #G_L#22862, #active#22895, #bucket#22878, #condition#22888, #delta#22856, #init_arg#22899, #start#22857, D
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

# block kernel 50
# arguments: #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22888 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#22928 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#22858_prev#22894, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #condition#22888, #delta#22856, #init_arg#22928, #start#22857, D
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

# block kernel 51
# arguments: ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22888 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #condition#22888, #delta#22856, #start#22857, D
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

# block kernel 52
# arguments: #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#22880 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 53
# arguments: #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#22880 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22920 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #init_arg#22920, #lo#22881, #start#22857, D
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

# block kernel 54
# arguments: ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22921 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_in_dense#22921, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 55
# arguments: #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#22880 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_in_dense#22921, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 56
# arguments: #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_nnz#22924 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22893_use_dense#22922 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22893_to_sparse#22923 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_to_sparse#22923, ##active#22893_use_dense#22922, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 57
# arguments: #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_use_dense#22922 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_use_dense#22922, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 58
# arguments: #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 59
# arguments: ##active#22893_stored#22925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_use_dense#22922 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_use_dense#22922, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 60
# arguments: ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_use_dense#22922 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_use_dense#22922, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 61
# arguments: ##active#22893_use_dense#22922 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22921 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_in_dense#22921, ##active#22893_use_dense#22922, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 62
# arguments: #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_in_dense#22921, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket_prev#22859, #D_reached#22883, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 63
# arguments: ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_in_dense#22921, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket_prev#22859, #D_reached#22883, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 64
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#22880 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_in_dense#22921, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 65
# arguments: ##active#22893_in_dense#22921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_alt#22926 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_in_alt#22926, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 66
# arguments: ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #G_H#22865, #G_L#22862, #active#22893, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 67
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#22885 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#22879 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22888 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #condition#22888, #delta#22856, #start#22857, D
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

# block kernel 68
# arguments: #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#22880 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 69
# arguments: #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#22880 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#22920 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #init_arg#22920, #lo#22881, #start#22857, D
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

# block kernel 70
# arguments: ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22921 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_in_dense#22921, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 71
# arguments: #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#22880 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_in_dense#22921, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 72
# arguments: #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_nnz#22924 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22893_use_dense#22922 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22893_to_sparse#22923 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_to_sparse#22923, ##active#22893_use_dense#22922, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 73
# arguments: #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_use_dense#22922 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_use_dense#22922, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 74
# arguments: #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 75
# arguments: ##active#22893_stored#22925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_use_dense#22922 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_use_dense#22922, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 76
# arguments: ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_use_dense#22922 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_use_dense#22922, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 77
# arguments: ##active#22893_use_dense#22922 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22921 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_in_dense#22921, ##active#22893_use_dense#22922, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 78
# arguments: #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_in_dense#22921, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket_prev#22859, #D_reached#22883, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 79
# arguments: ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_in_dense#22921, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket_prev#22859, #D_reached#22883, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 80
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#22883 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#22859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_dense#22921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#22880 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_in_dense#22921, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #D_bucket_prev#22859, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #condition#22887, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 81
# arguments: ##active#22893_in_dense#22921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22893_in_alt#22926 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22893_alt#22919, ##active#22893_in_alt#22926, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 82
# arguments: ##active#22893_alt#22919 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #hi#22882, #lo#22881, #start#22857, D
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

# block kernel 83
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#22881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_bucket#22858, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #start#22857, D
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

# block kernel 84
# arguments: ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_nnz#22932 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22895_use_dense#22930 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22895_to_sparse#22931 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_to_sparse#22931, ##active#22895_use_dense#22930, #D_bucket#22858, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #start#22857, D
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

# block kernel 85
# arguments: #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_use_dense#22930 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_use_dense#22930, #D_bucket#22858, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #start#22857, D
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

# block kernel 86
# arguments: ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, #D_bucket#22858, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #start#22857, D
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

# block kernel 87
# arguments: ##active#22895_stored#22933 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_use_dense#22930 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_use_dense#22930, #D_bucket#22858, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #start#22857, D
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

# block kernel 88
# arguments: ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_use_dense#22930 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_use_dense#22930, #D_bucket#22858, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #start#22857, D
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

# block kernel 89
# arguments: ##active#22895_use_dense#22930 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_in_dense#22929, ##active#22895_use_dense#22930, #D_bucket#22858, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #start#22857, D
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

# block kernel 90
# arguments: #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#22885 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_reached_heavy#22885, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #start#22857, D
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

# block kernel 91
# arguments: ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#22858 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#22885 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #D_reached_heavy#22885, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #delta#22856, #start#22857, D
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

# block kernel 92
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#22885 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#22878 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#22857 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#22856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22858_prev#22894 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_alt#22927 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#22865 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22862 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#22879 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22888 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22858_prev#22894, ##active#22895_alt#22927, ##active#22895_in_dense#22929, #G_H#22865, #G_L#22862, #active#22893, #active#22895, #bucket#22878, #condition#22888, #delta#22856, #start#22857, D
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

# block kernel 93
# arguments: ##active#22895_in_dense#22929 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22895_in_alt#22934 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22895_in_alt#22934, D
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

# block kernel 94
# arguments: ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#23055 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#22897_alt#22935_stored#22975, ##active#22897_nnz#22940, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, #changed#23055, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_189ddc98883049b49096a92a88c6edb1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v13,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 95
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#22902 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###active#22897_alt#22935_stored#22975, ##active#22897_nnz#22940, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, #D_prev#22896, #init_arg#22902, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = 1
    Finch.@finch_kernel function kernel_474da88cf54349f28ff291135f12edcf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v19 = 1:v15
            v13[v19] <<Finch.initwrite(Inf)>>= v0[v19]
        end
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v13,v14,v6,v7,v8,v9,v10,v11,v0,v12
    end
end)

# block kernel 96
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#22936 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###active#22897_alt#22935_stored#22975, ##active#22897_nnz#22940, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, #D_prev#22896, #init_arg#22936, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = 1
        v19 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_976b0c7340ba4dc59dd2b8711a9a719a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v22)
        v15 .= Inf
        for v23 = 1:v17
            if !isequal(v0[v23],Inf)
                for v24 = 1:v19
                    v15[v24] <<min>>= (v0[v23] + v1[v24,v23])
                end
            end
        end
        for v25 = 1:v22
            v0[v25] <<min>>= v15[v25]
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v0,v1
    end
end)

# block kernel 97
# arguments: ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22897_in_dense#22937 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#23021 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#22897_alt#22935_stored#22975, ##active#22897_alt#22935, ##active#22897_in_dense#22937, ##active#22897_nnz#22940, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, #D_prev#22896, #changed#23021, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7cde1164a8b1415292294192f8a1a9bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= true
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v15,v2,v3,v4,v5,v6,v16,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 98
# arguments: #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22897_in_dense#22937 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ###active#22897_alt#22935_stored#22975, ##active#22897_alt#22935, ##active#22897_in_dense#22937, ##active#22897_nnz#22940, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, #D_prev#22896, #active#22897, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = 1
        v21 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_190f619397584a6795b50d2f33069006(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v21,v23,v24)
        v16 .= Inf
        for v25 = 1:v18
            v16[v25] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v25],v1[v25]),v1[v25],Inf)
        end
        for v26 = 1:v23
            if !isequal(v16[v26],Inf)
                v0[v26] := v1[v26]
            end
        end
        v17 .= Inf
        for v27 = 1:v23
            if !isequal(v16[v27],Inf)
                for v28 = 1:v21
                    v17[v28] <<min>>= (v16[v27] + v2[v28,v27])
                end
            end
        end
        for v29 = 1:v24
            v1[v29] <<min>>= v17[v29]
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v16,v10,v11,v12,v13,v14,v15,v1,v17,v2
    end
end)

# block kernel 99
# arguments: ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22897_in_dense#22937 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#22981 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#22897_alt#22935_stored#22975, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_in_dense#22937, ##active#22897_nnz#22940, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, #D_prev#22896, #G_T#22968, #G_stored#22970, #active#22897, #changed#22981, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_48014b34525a45b6be2a072c8bd9c5b2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v22,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 100
# arguments: ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22897_in_dense#22937 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ####active#22897_alt#22935_stored#22975_prev#22982, ###active#22897_alt#22935_prev#22984, ###active#22897_alt#22935_stored#22975, ###active#22897_in_dense#22937_prev#22987, ###active#22897_nnz#22940_prev#22989, ###active#22897_stored#22941_prev#22991, ###active#22897_to_sparse#22939_prev#22993, ###active#22897_use_dense#22938_prev#22995, ##D_prev#22896_prev#22997, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_in_dense#22937, ##active#22897_nnz#22940, ##active#22897_prev#23000, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##push_pull_condition#22973_prev#23003, ##push_pull_condition#22980_prev#23005, ##push_pull_cost#22971_prev#23007, ##push_pull_cost#22972_prev#23009, ##push_pull_cost#22978_prev#23011, ##push_pull_cost#22979_prev#23013, #D_new_prev#23018, #D_prev#22896, #D_prev#23015, #G_T#22968, #G_stored#22970, #active#22897, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v39 = 1
        v40 = 1
        v41 = 1
        v42 = 1
        v43 = 1
    Finch.@finch_kernel function kernel_0b3b2ba72a6f4a5eb65d4e5da8d9e486(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= v0[]
        v23 .= Inf
        for v53 = 1:v39
            if !isequal(v1[v53],Inf)
                v23[v53] <<Finch.initwrite(Inf)>>= v1[v53]
            end
        end
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= v2[]
        v25 .= 0
        v25[] <<Finch.initwrite(0)>>= v3[]
        v26 .= 0.0
        v26[] <<Finch.initwrite(0.0)>>= v4[]
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= v5[]
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= v6[]
        v29 .= Inf
        for v54 = 1:v40
            v29[v54] <<Finch.initwrite(Inf)>>= v7[v54]
        end
        v30 .= Inf
        for v55 = 1:v41
            v30[v55] <<Finch.initwrite(Inf)>>= v8[v55]
        end
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= v9[]
        v32 .= false
        v32[] <<Finch.initwrite(false)>>= v10[]
        v33 .= 0.0
        v33[] <<Finch.initwrite(0.0)>>= v11[]
        v34 .= 0.0
        v34[] <<Finch.initwrite(0.0)>>= v12[]
        v35 .= 0.0
        v35[] <<Finch.initwrite(0.0)>>= v13[]
        v36 .= 0.0
        v36[] <<Finch.initwrite(0.0)>>= v14[]
        v37 .= Inf
        for v56 = 1:v42
            v37[v56] <<Finch.initwrite(Inf)>>= v15[v56]
        end
        v38 .= Inf
        for v57 = 1:v43
            v38[v57] <<Finch.initwrite(Inf)>>= v16[v57]
        end
        return v22,v23,v0,v24,v25,v26,v27,v28,v29,v17,v18,v1,v2,v3,v30,v4,v5,v31,v32,v33,v34,v35,v36,v38,v7,v37,v19,v20,v8,v9,v10,v11,v12,v13,v14,v15,v21
    end
end)

# block kernel 101
# arguments: #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#22897_alt#22935_stored#22975_prev#22982, ###active#22897_alt#22935_prev#22984, ###active#22897_alt#22935_stored#22975, ###active#22897_in_dense#22937_prev#22987, ###active#22897_nnz#22940_prev#22989, ###active#22897_stored#22941_prev#22991, ###active#22897_to_sparse#22939_prev#22993, ###active#22897_use_dense#22938_prev#22995, ##D_prev#22896_prev#22997, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_nnz#22940, ##active#22897_prev#23000, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, ##push_pull_condition#22973_prev#23003, ##push_pull_condition#22980_prev#23005, ##push_pull_cost#22971_prev#23007, ##push_pull_cost#22972_prev#23009, ##push_pull_cost#22978_prev#23011, ##push_pull_cost#22979_prev#23013, #D_new_prev#23018, #D_prev#22896, #D_prev#23015, #G_T#22968, #G_stored#22970, #active#22897, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v36 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v37 = 1
        v49 = 1
    Finch.@finch_kernel function kernel_4db76fefbb52407f92987761e15ca24d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v49)
        v33 .= Inf
        for v50 = 1:v37
            v33[v50] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v50],v1[v50]),v1[v50],Inf)
        end
        v34 .= 0
        for v51 = 1:v49
            v34[] += !isequal(v33[v51],Inf)
        end
        v35 .= false
        v35[] <<Finch.initwrite(false)>>= (v34[] > (0.1 * finch_size(v33,0)))
        v36 .= false
        v36[] <<Finch.initwrite(false)>>= !(v35[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v34,v14,v15,v36,v35,v16,v17,v18,v19,v20,v21,v22,v0,v23,v24,v25,v33,v26,v27,v28,v29,v30,v31,v1,v32
    end
end)

# block kernel 102
# arguments: #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ####active#22897_alt#22935_stored#22975_prev#22982, ###active#22897_alt#22935_prev#22984, ###active#22897_alt#22935_stored#22975, ###active#22897_in_dense#22937_prev#22987, ###active#22897_nnz#22940_prev#22989, ###active#22897_stored#22941_prev#22991, ###active#22897_to_sparse#22939_prev#22993, ###active#22897_use_dense#22938_prev#22995, ##D_prev#22896_prev#22997, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_nnz#22940, ##active#22897_prev#23000, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, ##push_pull_condition#22973_prev#23003, ##push_pull_condition#22980_prev#23005, ##push_pull_cost#22971_prev#23007, ##push_pull_cost#22972_prev#23009, ##push_pull_cost#22978_prev#23011, ##push_pull_cost#22979_prev#23013, #D_new_prev#23018, #D_prev#22896, #D_prev#23015, #G_T#22968, #G_stored#22970, #active#22897, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v37 = 1
    Finch.@finch_kernel function kernel_07e55f36bb2a408595757804f99a5f61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v36 .= Inf
        for v50 = 1:v37
            if !isequal(v0[v50],Inf)
                v36[v50] <<Finch.initwrite(Inf)>>= v0[v50]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v36,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v0,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 103
# arguments: #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ####active#22897_alt#22935_stored#22975_prev#22982, ###active#22897_alt#22935_prev#22984, ###active#22897_alt#22935_stored#22975, ###active#22897_in_dense#22937_prev#22987, ###active#22897_nnz#22940_prev#22989, ###active#22897_stored#22941_prev#22991, ###active#22897_to_sparse#22939_prev#22993, ###active#22897_use_dense#22938_prev#22995, ##D_prev#22896_prev#22997, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_nnz#22940, ##active#22897_prev#23000, ##active#22897_to_sparse#22939, ##push_pull_condition#22973_prev#23003, ##push_pull_condition#22980_prev#23005, ##push_pull_cost#22971_prev#23007, ##push_pull_cost#22972_prev#23009, ##push_pull_cost#22978_prev#23011, ##push_pull_cost#22979_prev#23013, #D_new_prev#23018, #D_prev#22896, #D_prev#23015, #G_T#22968, #G_stored#22970, #active#22897, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v34 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v35 = 1
    Finch.@finch_kernel function kernel_a79f4a2d7b4a4e6fad0e23c2cb6ddf5f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34 .= Inf
        for v48 = 1:v35
            if !isequal(ifelse(!isequal(v0[v48],v1[v48]),v1[v48],Inf),Inf)
                v34[v48] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v48],v1[v48]),v1[v48],Inf)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v0,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v1,v33
    end
end)

# block kernel 104
# arguments: ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#22897_alt#22935_stored#22975_prev#22982, ###active#22897_alt#22935_prev#22984, ###active#22897_alt#22935_stored#22975, ###active#22897_in_dense#22937_prev#22987, ###active#22897_nnz#22940_prev#22989, ###active#22897_stored#22941_prev#22991, ###active#22897_to_sparse#22939_prev#22993, ###active#22897_use_dense#22938_prev#22995, ##D_prev#22896_prev#22997, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_nnz#22940, ##active#22897_prev#23000, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, ##push_pull_condition#22973_prev#23003, ##push_pull_condition#22980_prev#23005, ##push_pull_cost#22971_prev#23007, ##push_pull_cost#22972_prev#23009, ##push_pull_cost#22978_prev#23011, ##push_pull_cost#22979_prev#23013, #D_new_prev#23018, #D_prev#22896, #D_prev#23015, #G_T#22968, #G_stored#22970, #active#22897, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2149cdf9155c41d5958d9675e22c7c49(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36)
        v36 .= false
        v36[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v13,v14,v0,v15,v36,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 105
# arguments: ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ####active#22897_alt#22935_stored#22975_prev#22982, ###active#22897_alt#22935_prev#22984, ###active#22897_alt#22935_stored#22975, ###active#22897_in_dense#22937_prev#22987, ###active#22897_nnz#22940_prev#22989, ###active#22897_stored#22941_prev#22991, ###active#22897_to_sparse#22939_prev#22993, ###active#22897_use_dense#22938_prev#22995, ##D_prev#22896_prev#22997, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_nnz#22940, ##active#22897_prev#23000, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, ##push_pull_condition#22973_prev#23003, ##push_pull_condition#22980_prev#23005, ##push_pull_cost#22971_prev#23007, ##push_pull_cost#22972_prev#23009, ##push_pull_cost#22978_prev#23011, ##push_pull_cost#22979_prev#23013, #D_new_prev#23018, #D_prev#22896, #D_prev#23015, #G_T#22968, #G_stored#22970, #active#22897, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v37 = 1
    Finch.@finch_kernel function kernel_deca0632d1204ce7976d0770ed4bfd0b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v36 .= Inf
        for v50 = 1:v37
            v36[v50] <<Finch.initwrite(Inf)>>= v0[v50]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v36,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 106
# arguments: ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22897_in_dense#22937 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#22897_alt#22935_stored#22975_prev#22982, ###active#22897_alt#22935_prev#22984, ###active#22897_alt#22935_stored#22975, ###active#22897_in_dense#22937_prev#22987, ###active#22897_nnz#22940_prev#22989, ###active#22897_stored#22941_prev#22991, ###active#22897_to_sparse#22939_prev#22993, ###active#22897_use_dense#22938_prev#22995, ##D_prev#22896_prev#22997, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_in_dense#22937, ##active#22897_nnz#22940, ##active#22897_prev#23000, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, ##push_pull_condition#22973_prev#23003, ##push_pull_condition#22980_prev#23005, ##push_pull_cost#22971_prev#23007, ##push_pull_cost#22972_prev#23009, ##push_pull_cost#22978_prev#23011, ##push_pull_cost#22979_prev#23013, #D_new_prev#23018, #D_prev#22896, #D_prev#23015, #G_T#22968, #G_stored#22970, #active#22897, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2d136c5137f74b81a77ad8d914440854(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v37 .= false
        v37[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v37,v13,v14,v15,v16,v0,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36
    end
end)

# block kernel 107
# arguments: #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22897_in_dense#22937 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#22897_alt#22935_stored#22975_prev#22982, ###active#22897_alt#22935_prev#22984, ###active#22897_alt#22935_stored#22975, ###active#22897_in_dense#22937_prev#22987, ###active#22897_nnz#22940_prev#22989, ###active#22897_stored#22941_prev#22991, ###active#22897_to_sparse#22939_prev#22993, ###active#22897_use_dense#22938_prev#22995, ##D_prev#22896_prev#22997, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_in_dense#22937, ##active#22897_nnz#22940, ##active#22897_prev#23000, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, ##push_pull_condition#22973_prev#23003, ##push_pull_condition#22980_prev#23005, ##push_pull_cost#22971_prev#23007, ##push_pull_cost#22972_prev#23009, ##push_pull_cost#22978_prev#23011, ##push_pull_cost#22979_prev#23013, #D_new_prev#23018, #D_prev#22896, #D_prev#23015, #G_T#22968, #G_stored#22970, #active#22897, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v38 = 1
    Finch.@finch_kernel function kernel_c6a3c4a08d61440f943a72e47deba93e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38)
        for v51 = 1:v38
            if !isequal(v0[v51],Inf)
                v2[v51] := v1[v51]
            end
        end
        v35 .= 0.0
        v35[] <<Finch.initwrite(0.0)>>= (max(finch_size(v3,0),1) * max(min(finch_size(v0,0),v4[]),1))
        v36 .= 0.0
        v36[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v5,0)),1) * max(v6[],1))
        v37 .= false
        v37[] <<Finch.initwrite(false)>>= (v35[] <= v36[])
        return v7,v8,v9,v10,v11,v12,v13,v14,v15,v4,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v2,v31,v3,v6,v0,v37,v32,v35,v36,v33,v34,v1,v5
    end
end)

# block kernel 108
# arguments: #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22897_in_dense#22937 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#28248 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ####active#22897_alt#22935_stored#22975_prev#22982, ###active#22897_alt#22935_prev#22984, ###active#22897_alt#22935_stored#22975, ###active#22897_in_dense#22937_prev#22987, ###active#22897_nnz#22940_prev#22989, ###active#22897_stored#22941_prev#22991, ###active#22897_to_sparse#22939_prev#22993, ###active#22897_use_dense#22938_prev#22995, ##D_prev#22896_prev#22997, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_in_dense#22937, ##active#22897_nnz#22940, ##active#22897_prev#23000, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, ##push_pull_condition#22973_prev#23003, ##push_pull_condition#22980_prev#23005, ##push_pull_cost#22971_prev#23007, ##push_pull_cost#22972_prev#23009, ##push_pull_cost#22978_prev#23011, ##push_pull_cost#22979_prev#23013, #D_new_prev#23018, #D_prev#22896, #D_prev#23015, #G_T#22968, #G_stored#22970, #active#22897, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v39 = Finch.ShortCircuitScalar{Inf, Float64}()
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_deffa6292e294ce4a4b3774cc7650dde(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
        v38 .= Inf
        for v54 = 1:v41
            v39 .= Inf
            for v55 = 1:v40
                v39[] <<min>>= (v0[v55] + v1[v55,v54])
            end
            v38[v54] <<min>>= v39[]
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v1,v29,v0,v30,v31,v32,v33,v34,v35,v36,v38,v37
    end
end)

# block kernel 109
# arguments: #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22897_in_dense#22937 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ####active#22897_alt#22935_stored#22975_prev#22982, ###active#22897_alt#22935_prev#22984, ###active#22897_alt#22935_stored#22975, ###active#22897_in_dense#22937_prev#22987, ###active#22897_nnz#22940_prev#22989, ###active#22897_stored#22941_prev#22991, ###active#22897_to_sparse#22939_prev#22993, ###active#22897_use_dense#22938_prev#22995, ##D_prev#22896_prev#22997, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_in_dense#22937, ##active#22897_nnz#22940, ##active#22897_prev#23000, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, ##push_pull_condition#22973_prev#23003, ##push_pull_condition#22980_prev#23005, ##push_pull_cost#22971_prev#23007, ##push_pull_cost#22972_prev#23009, ##push_pull_cost#22978_prev#23011, ##push_pull_cost#22979_prev#23013, #D_new_prev#23018, #D_prev#22896, #D_prev#23015, #G_T#22968, #G_stored#22970, #active#22897, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v39 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_be4b8c00a1724cf0b278f64ac97ed1cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v41)
        v38 .= Inf
        for v53 = 1:v39
            if !isequal(v0[v53],Inf)
                for v54 = 1:v41
                    v38[v54] <<min>>= (v0[v53] + v1[v54,v53])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v0,v31,v32,v33,v34,v35,v36,v37,v38,v1
    end
end)

# block kernel 110
# arguments: ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_in_dense#22937 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#22897_alt#22935_stored#22975_prev#22982, ###active#22897_alt#22935_prev#22984, ###active#22897_in_dense#22937_prev#22987, ###active#22897_nnz#22940_prev#22989, ###active#22897_stored#22941_prev#22991, ###active#22897_to_sparse#22939_prev#22993, ###active#22897_use_dense#22938_prev#22995, ##D_prev#22896_prev#22997, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_in_dense#22937, ##active#22897_nnz#22940, ##active#22897_prev#23000, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, ##push_pull_condition#22973_prev#23003, ##push_pull_condition#22980_prev#23005, ##push_pull_cost#22971_prev#23007, ##push_pull_cost#22972_prev#23009, ##push_pull_cost#22978_prev#23011, ##push_pull_cost#22979_prev#23013, #D_new_prev#23018, #D_prev#22896, #D_prev#23015, #G_T#22968, #G_stored#22970, #active#22897, #push_pull_condition#22973, #push_pull_cost#22971, #push_pull_cost#22972, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v34 = 1
    Finch.@finch_kernel function kernel_79e64a05667740d3baeba03a420e60ab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        for v47 = 1:v34
            if !isequal(v0[v47],Inf)
                v2[v47] := v1[v47]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v2,v26,v27,v28,v29,v30,v31,v32,v1,v33
    end
end)

# block kernel 111
# arguments: #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22897_in_dense#22937 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#22897_alt#22935_stored#22975_prev#22982, ###active#22897_alt#22935_prev#22984, ###active#22897_alt#22935_stored#22975, ###active#22897_in_dense#22937_prev#22987, ###active#22897_nnz#22940_prev#22989, ###active#22897_stored#22941_prev#22991, ###active#22897_to_sparse#22939_prev#22993, ###active#22897_use_dense#22938_prev#22995, ##D_prev#22896_prev#22997, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_in_dense#22937, ##active#22897_nnz#22940, ##active#22897_prev#23000, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, ##push_pull_condition#22973_prev#23003, ##push_pull_condition#22980_prev#23005, ##push_pull_cost#22971_prev#23007, ##push_pull_cost#22972_prev#23009, ##push_pull_cost#22978_prev#23011, ##push_pull_cost#22979_prev#23013, #D_new_prev#23018, #D_prev#22896, #D_prev#23015, #G_T#22968, #G_stored#22970, #active#22897, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b3350dc1848a4f7caf57a8135740ba87(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v35 .= 0.0
        v35[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v36 .= 0.0
        v36[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v37 .= false
        v37[] <<Finch.initwrite(false)>>= (v35[] <= v36[])
        return v5,v6,v1,v7,v8,v9,v10,v11,v12,v13,v2,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v0,v4,v30,v31,v37,v32,v33,v35,v36,v34,v3
    end
end)

# block kernel 112
# arguments: ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_in_dense#22937 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#28528 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ####active#22897_alt#22935_stored#22975_prev#22982, ###active#22897_alt#22935_prev#22984, ###active#22897_alt#22935_stored#22975, ###active#22897_in_dense#22937_prev#22987, ###active#22897_nnz#22940_prev#22989, ###active#22897_stored#22941_prev#22991, ###active#22897_to_sparse#22939_prev#22993, ###active#22897_use_dense#22938_prev#22995, ##D_prev#22896_prev#22997, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_in_dense#22937, ##active#22897_nnz#22940, ##active#22897_prev#23000, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, ##push_pull_condition#22973_prev#23003, ##push_pull_condition#22980_prev#23005, ##push_pull_cost#22971_prev#23007, ##push_pull_cost#22972_prev#23009, ##push_pull_cost#22978_prev#23011, ##push_pull_cost#22979_prev#23013, #D_new_prev#23018, #D_prev#22896, #D_prev#23015, #G_T#22968, #G_stored#22970, #active#22897, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v39 = Finch.ShortCircuitScalar{Inf, Float64}()
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_625a9d047451402fa6b1ee6501339402(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
        v38 .= Inf
        for v54 = 1:v41
            v39 .= Inf
            for v55 = 1:v40
                v39[] <<min>>= (v0[Finch.follow(v55)] + v1[v55,v54])
            end
            v38[v54] <<min>>= v39[]
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v1,v28,v29,v30,v31,v32,v33,v34,v35,v36,v38,v37
    end
end)

# block kernel 113
# arguments: ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_in_dense#22937 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ####active#22897_alt#22935_stored#22975_prev#22982, ###active#22897_alt#22935_prev#22984, ###active#22897_alt#22935_stored#22975, ###active#22897_in_dense#22937_prev#22987, ###active#22897_nnz#22940_prev#22989, ###active#22897_stored#22941_prev#22991, ###active#22897_to_sparse#22939_prev#22993, ###active#22897_use_dense#22938_prev#22995, ##D_prev#22896_prev#22997, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_in_dense#22937, ##active#22897_nnz#22940, ##active#22897_prev#23000, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, ##push_pull_condition#22973_prev#23003, ##push_pull_condition#22980_prev#23005, ##push_pull_cost#22971_prev#23007, ##push_pull_cost#22972_prev#23009, ##push_pull_cost#22978_prev#23011, ##push_pull_cost#22979_prev#23013, #D_new_prev#23018, #D_prev#22896, #D_prev#23015, #G_T#22968, #G_stored#22970, #active#22897, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v39 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_5630d717324c4bf59dd04c30b899fe6c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v41)
        v38 .= Inf
        for v53 = 1:v39
            if !isequal(v0[v53],Inf)
                for v54 = 1:v41
                    v38[v54] <<min>>= (v0[v53] + v1[v54,v53])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v1
    end
end)

# block kernel 114
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_stored#22975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ####active#22897_alt#22935_stored#22975_prev#22982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_alt#22935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#22897_alt#22935_prev#22984 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#22897_in_dense#22937 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_in_dense#22937_prev#22987 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_nnz#22940 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22897_nnz#22940_prev#22989 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22897_stored#22941 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#22897_stored#22941_prev#22991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22897_to_sparse#22939 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_to_sparse#22939_prev#22993 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_use_dense#22938 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_prev#22995 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22896 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#22896_prev#22997 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#22897 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_prev#23000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#22973 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22973_prev#23003 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#22980 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_prev#23005 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#22971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22971_prev#23007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22972_prev#23009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22978_prev#23011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22979 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#22979_prev#23013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#23015 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#23018 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#22968_stored#22969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22974_stored#22976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#22970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#22897_alt#22935_stored#22975_changed#22983 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_alt#22935_changed#22986 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_in_dense#22937_changed#22988 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_nnz#22940_changed#22990 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_stored#22941_changed#22992 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_to_sparse#22939_changed#22994 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#22897_use_dense#22938_changed#22996 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#22896_changed#22999 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22897_changed#23002 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22973_changed#23004 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#22980_changed#23006 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22971_changed#23008 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22972_changed#23010 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22978_changed#23012 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#22979_changed#23014 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#23017 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#23020 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#22981 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#22897_alt#22935_stored#22975, ##G_T#22968_stored#22969, ##G_T#22974_stored#22976, ##active#22897_alt#22935, ##active#22897_in_dense#22937, ##active#22897_nnz#22940, ##active#22897_stored#22941, ##active#22897_to_sparse#22939, ##active#22897_use_dense#22938, #D_prev#22896, #G_T#22968, #G_stored#22970, #active#22897, #changed#22981, #push_pull_condition#22973, #push_pull_condition#22980, #push_pull_cost#22971, #push_pull_cost#22972, #push_pull_cost#22978, #push_pull_cost#22979, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v39 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v40 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v41 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v42 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v43 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v44 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v45 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v46 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v47 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v48 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v49 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v50 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v51 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v52 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v53 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v54 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v55 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v56 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v57 = 1
        v58 = 1
        v59 = 1
        v61 = 1
        v63 = 1
    Finch.@finch_kernel function kernel_f45fa0fffb3f4207929fc215aacb3a0e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43,v44,v45,v46,v47,v48,v49,v50,v51,v52,v53,v54,v55,v56,v57,v58,v59,v61,v63)
        for v71 = 1:v58
            v0[v71] <<min>>= v1[v71]
        end
        v39 .= false
        v39[] <<Finch.initwrite(false)>>= !isequal(v2[],v3[])
        v40 .= false
        for v72 = 1:v59
            v40[] |= !isequal(v4[v72],v5[v72])
        end
        v41 .= false
        v41[] <<Finch.initwrite(false)>>= !isequal(v6[],v7[])
        v42 .= false
        v42[] <<Finch.initwrite(false)>>= !isequal(v8[],v9[])
        v43 .= false
        v43[] <<Finch.initwrite(false)>>= !isequal(v10[],v11[])
        v44 .= false
        v44[] <<Finch.initwrite(false)>>= !isequal(v12[],v13[])
        v45 .= false
        v45[] <<Finch.initwrite(false)>>= !isequal(v14[],v15[])
        v46 .= false
        for v73 = 1:v61
            v46[] |= !isequal(v16[v73],v17[v73])
        end
        v47 .= false
        for v74 = 1:v63
            v47[] |= !isequal(v18[v74],v19[v74])
        end
        v48 .= false
        v48[] <<Finch.initwrite(false)>>= !isequal(v20[],v21[])
        v49 .= false
        v49[] <<Finch.initwrite(false)>>= !isequal(v22[],v23[])
        v50 .= false
        v50[] <<Finch.initwrite(false)>>= !isequal(v24[],v25[])
        v51 .= false
        v51[] <<Finch.initwrite(false)>>= !isequal(v26[],v27[])
        v52 .= false
        v52[] <<Finch.initwrite(false)>>= !isequal(v28[],v29[])
        v53 .= false
        v53[] <<Finch.initwrite(false)>>= !isequal(v30[],v31[])
        v54 .= false
        for v75 = 1:v57
            v54[] |= !isequal(v0[v75],v32[v75])
        end
        v55 .= false
        for v76 = 1:v58
            v55[] |= !isequal(v1[v76],v33[v76])
        end
        v56 .= false
        v56[] <<Finch.initwrite(false)>>= Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(v39[],v40[]),v41[]),v42[]),v43[]),v44[]),v45[]),v46[]),v47[]),v48[]),v49[]),v50[]),v51[]),v52[]),v53[]),v54[]),v55[])
        return v2,v34,v35,v4,v6,v8,v10,v12,v14,v16,v36,v37,v18,v56,v20,v22,v24,v26,v28,v30,v0,v1,v38
    end
end)

# block kernel 115
# arguments: ##active#22897_in_dense#22937 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#22897_in_alt#22942 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22897_in_alt#22942, D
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
    local _init_arg_22854, ___active_22897_alt_22935_stored_22975, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, _ok_22890, _condition_22891, _delta_22856, _start_22857, _init_arg_22860, _D_bucket_22858, _ok_22868, _condition_22889, _bucket_22869, _remaining_22870, _condition_22877, _init_arg_22898, _active_22892, _G_T_22943, _G_stored_22945, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _lo_22872, _hi_22873, _count_22871, _condition_22876, _D_bucket_prev_22859, _push_pull_cost_22946, _push_pull_cost_22947, _push_pull_condition_22948, _D_reached_22874, _short_circuit_23399, _init_arg_22904, __active_22892_alt_22903, __active_22892_in_dense_22905, _push_pull_cost_22952, _push_pull_cost_22953, _push_pull_condition_22954, _short_circuit_23681, __active_22892_nnz_22908, __active_22892_use_dense_22906, __active_22892_to_sparse_22907, __active_22892_stored_22909, _push_pull_cost_22958, _push_pull_cost_22959, _push_pull_condition_22960, _short_circuit_24267, ___active_22892_alt_22903_stored_22962, _push_pull_cost_22965, _push_pull_cost_22966, _push_pull_condition_22967, _short_circuit_24414, __active_22892_in_alt_22910, _G_L_22862, _G_H_22865, _bucket_22878, _remaining_22879, _condition_22888, _lo_22881, _hi_22882, _count_22880, _condition_22887, _init_arg_22900, _active_22893, _D_reached_22883, _init_arg_22912, __active_22893_alt_22911, __active_22893_in_dense_22913, __active_22893_nnz_22916, __active_22893_use_dense_22914, __active_22893_to_sparse_22915, __active_22893_stored_22917, __active_22893_in_alt_22918, __D_bucket_22858_prev_22894, _init_arg_22901, _active_22895, _D_reached_heavy_22885, _init_arg_22899, _init_arg_22928, __active_22895_alt_22927, __active_22895_in_dense_22929, _init_arg_22920, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22893_nnz_22924, __active_22893_use_dense_22922, __active_22893_to_sparse_22923, __active_22893_stored_22925, __active_22893_in_alt_22926, __active_22895_nnz_22932, __active_22895_use_dense_22930, __active_22895_to_sparse_22931, __active_22895_stored_22933, __active_22895_in_alt_22934, _changed_23055, _D_prev_22896, _init_arg_22902, _active_22897, D_new, _init_arg_22936, __active_22897_alt_22935, __active_22897_in_dense_22937, _changed_23021, _G_T_22968, _G_stored_22970, __G_T_22968_stored_22969, __G_T_22974_stored_22976, _changed_22981, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __active_22897_prev_23000, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_prev_23015, _D_new_prev_23018, _short_circuit_28248, _short_circuit_28528, ____active_22897_alt_22935_stored_22975_changed_22983, ___active_22897_alt_22935_changed_22986, ___active_22897_in_dense_22937_changed_22988, ___active_22897_nnz_22940_changed_22990, ___active_22897_stored_22941_changed_22992, ___active_22897_to_sparse_22939_changed_22994, ___active_22897_use_dense_22938_changed_22996, __D_prev_22896_changed_22999, __active_22897_changed_23002, __push_pull_condition_22973_changed_23004, __push_pull_condition_22980_changed_23006, __push_pull_cost_22971_changed_23008, __push_pull_cost_22972_changed_23010, __push_pull_cost_22978_changed_23012, __push_pull_cost_22979_changed_23014, _D_changed_23017, _D_new_changed_23020, __active_22897_in_alt_22942
    glam_args = (G, source, )
    _init_arg_22854 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (___active_22897_alt_22935_stored_22975, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _init_arg_22854, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, G, source, ) = kernel_e489c970a3494251a658c76794d8d840(G, ___active_22897_alt_22935_stored_22975, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, source, _init_arg_22854)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22854[]))), Int(_init_arg_22854[])))
    _init_arg_22854 = glam_release!(_init_arg_22854, glam_args)
    _ok_22890 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_22891 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (___active_22897_alt_22935_stored_22975, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _condition_22891, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, ) = kernel_a1cba1af5f634eb6af4775280305d2e2(D, source, G, ___active_22897_alt_22935_stored_22975, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, _ok_22890, _condition_22891, finch_size(G, 0), finch_size(G, 1))
    _ok_22890 = glam_release!(_ok_22890, glam_args)
    if _condition_22891[]
        _condition_22891 = glam_release!(_condition_22891, glam_args)
        _delta_22856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_22857 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_22860 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_22856, _init_arg_22860, _start_22857, D, G, ) = kernel_f5febd6deb4d4845962cc7587116a1b2(D, G, _delta_22856, _start_22857, _init_arg_22860, finch_size(D, 0))
        _D_bucket_22858 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22860[]))), Int(_init_arg_22860[])))
        _init_arg_22860 = glam_release!(_init_arg_22860, glam_args)
        _ok_22868 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_22889 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_22858, _condition_22889, _delta_22856, _start_22857, D, G, ) = kernel_84d370e70f4a4393934234a791bafae2(G, _delta_22856, _D_bucket_22858, _start_22857, D, _ok_22868, _condition_22889, finch_size(G, 0), finch_size(G, 1))
        _ok_22868 = glam_release!(_ok_22868, glam_args)
        if _condition_22889[]
            _condition_22889 = glam_release!(_condition_22889, glam_args)
            _bucket_22869 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_22870 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_22877 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_22898 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_bucket_22869, _condition_22877, _delta_22856, _init_arg_22898, _start_22857, D, G, ) = kernel_ea6ffbccfcb44128bc3aaad69e1a2257(_D_bucket_22858, _delta_22856, _start_22857, D, G, _bucket_22869, _remaining_22870, _condition_22877, _init_arg_22898)
            _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
            _remaining_22870 = glam_release!(_remaining_22870, glam_args)
            _active_22892 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22898[]))), Int(_init_arg_22898[])))
            _init_arg_22898 = glam_release!(_init_arg_22898, glam_args)
            _G_T_22943 = glam_transpose(G, (1, 0,))
            _G_stored_22945 = glam_dimension_size(G, 1)
            __G_T_22943_stored_22944 = glam_dimension_size(_G_T_22943, 1)
            __G_T_22949_stored_22950 = glam_dimension_size(_G_T_22943, 1)
            __G_T_22955_stored_22956 = glam_dimension_size(_G_T_22943, 1)
            __G_T_22961_stored_22963 = glam_dimension_size(_G_T_22943, 1)
            while _condition_22877[]
                _condition_22877 = glam_release!(_condition_22877, glam_args)
                _lo_22872 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_22873 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_22858 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_22871 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_22876 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _D_bucket_22858, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _condition_22876, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_8b486eafa5954a37b69046bb27f80c40(_start_22857, _bucket_22869, _delta_22856, D, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _G_T_22943, _G_stored_22945, _active_22892, G, _lo_22872, _hi_22873, _D_bucket_22858, _count_22871, _condition_22876, finch_size(D, 0), finch_size(_D_bucket_22858, 0))
                _count_22871 = glam_release!(_count_22871, glam_args)
                while _condition_22876[]
                    _condition_22876 = glam_release!(_condition_22876, glam_args)
                    _D_bucket_prev_22859 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_22858, 0), ))
                    _push_pull_cost_22946 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_22947 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_22948 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _push_pull_condition_22948, _start_22857, D, G, ) = kernel_5c88432274934abab786e3a6a45fa6dd(_D_bucket_22858, _G_T_22943, __G_T_22943_stored_22944, G, _G_stored_22945, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, _D_bucket_prev_22859, _push_pull_cost_22946, _push_pull_cost_22947, _push_pull_condition_22948, finch_size(_D_bucket_22858, 0))
                    _push_pull_cost_22946 = glam_release!(_push_pull_cost_22946, glam_args)
                    _push_pull_cost_22947 = glam_release!(_push_pull_cost_22947, glam_args)
                    if _push_pull_condition_22948[]
                        _push_pull_condition_22948 = glam_release!(_push_pull_condition_22948, glam_args)
                        _D_reached_22874 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_22943, 0), ))
                        _short_circuit_23399 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _D_bucket_prev_22859, _D_reached_22874, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_7cf5514445c343648d28faffbebfe0c9(_D_bucket_22858, _G_T_22943, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _D_bucket_prev_22859, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, _D_reached_22874, _short_circuit_23399, finch_size(_D_bucket_22858, 0), finch_size(_G_T_22943, 0))
                        _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                        _short_circuit_23399 = glam_release!(_short_circuit_23399, glam_args)
                    else
                        _push_pull_condition_22948 = glam_release!(_push_pull_condition_22948, glam_args)
                        _D_reached_22874 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                        (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _D_bucket_prev_22859, _D_reached_22874, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_33f4e5db74e24c898d153aa927950313(_D_bucket_22858, G, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, _D_reached_22874, finch_size(_D_bucket_22858, 0), finch_size(G, 1))
                        _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                    end
                    _D_bucket_22858 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_22871 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_22876 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_22904 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _condition_22876, _delta_22856, _hi_22873, _init_arg_22904, _lo_22872, _start_22857, D, G, ) = kernel_c07d3ac7e3874c638dc652d309b9d76f(D, _D_reached_22874, _lo_22872, _hi_22873, _D_bucket_prev_22859, _active_22892, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _G_T_22943, _G_stored_22945, _bucket_22869, _delta_22856, _start_22857, G, _D_bucket_22858, _count_22871, _condition_22876, _init_arg_22904, finch_size(D, 0), finch_size(_D_reached_22874, 0), finch_size(_D_bucket_22858, 0))
                    _D_reached_22874 = glam_release!(_D_reached_22874, glam_args)
                    _count_22871 = glam_release!(_count_22871, glam_args)
                    __active_22892_alt_22903 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22904[]))), Int(_init_arg_22904[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_22904[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_22904 = glam_release!(_init_arg_22904, glam_args)
                    __active_22892_in_dense_22905 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _condition_22876, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_e8ff31573d0b48118e7c889ee2c4110f(__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _condition_22876, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, __active_22892_in_dense_22905)
                    while _condition_22876[]
                        _condition_22876 = glam_release!(_condition_22876, glam_args)
                        _active_22892 = glam_release!(_active_22892, glam_args)
                        _active_22892 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_22859, 0), ))
                        _push_pull_cost_22952 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_22953 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_22954 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _push_pull_condition_22954, _start_22857, D, G, ) = kernel_ccd7cfb75cce4c94b557be11337dbae1(_D_bucket_prev_22859, _D_bucket_22858, _G_T_22943, __G_T_22949_stored_22950, G, _G_stored_22945, __G_T_22943_stored_22944, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, _active_22892, _push_pull_cost_22952, _push_pull_cost_22953, _push_pull_condition_22954, finch_size(_D_bucket_prev_22859, 0), finch_size(_active_22892, 0))
                        _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                        _push_pull_cost_22952 = glam_release!(_push_pull_cost_22952, glam_args)
                        _push_pull_cost_22953 = glam_release!(_push_pull_cost_22953, glam_args)
                        if _push_pull_condition_22954[]
                            _push_pull_condition_22954 = glam_release!(_push_pull_condition_22954, glam_args)
                            _D_reached_22874 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_22943, 0), ))
                            _short_circuit_23681 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _D_reached_22874, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_f74eea5f06cf4001844b38097c88663d(_active_22892, _G_T_22943, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _G_stored_22945, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, _D_reached_22874, _short_circuit_23681, finch_size(_active_22892, 0), finch_size(_G_T_22943, 0))
                            _short_circuit_23681 = glam_release!(_short_circuit_23681, glam_args)
                        else
                            _push_pull_condition_22954 = glam_release!(_push_pull_condition_22954, glam_args)
                            _D_reached_22874 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _D_reached_22874, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_01b90febe4a0427ea21f65af3850c552(_active_22892, G, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, _D_reached_22874, finch_size(_active_22892, 0), finch_size(G, 1))
                        end
                        _D_bucket_22858 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _count_22871 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_22876 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _condition_22876, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_f2da0bb343c14afc9a30ec23c10343a8(D, _D_reached_22874, _lo_22872, _hi_22873, _D_bucket_prev_22859, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _start_22857, G, _D_bucket_22858, _count_22871, _condition_22876, finch_size(D, 0), finch_size(_D_reached_22874, 0), finch_size(_D_bucket_22858, 0))
                        _D_reached_22874 = glam_release!(_D_reached_22874, glam_args)
                        _count_22871 = glam_release!(_count_22871, glam_args)
                        while _condition_22876[]
                            _condition_22876 = glam_release!(_condition_22876, glam_args)
                            if __active_22892_in_dense_22905[]
                                __active_22892_in_dense_22905 = glam_release!(__active_22892_in_dense_22905, glam_args)
                                _active_22892 = glam_release!(_active_22892, glam_args)
                                _active_22892 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_22859, 0), ))
                                __active_22892_nnz_22908 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                __active_22892_use_dense_22906 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_22892_to_sparse_22907 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_to_sparse_22907, __active_22892_use_dense_22906, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_fa334a6b2cf14c76a6e9c657b185b9c8(_D_bucket_prev_22859, _D_bucket_22858, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, _G_T_22943, _G_stored_22945, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, _active_22892, __active_22892_nnz_22908, __active_22892_use_dense_22906, __active_22892_to_sparse_22907, finch_size(_D_bucket_prev_22859, 0), finch_size(_active_22892, 0))
                                __active_22892_nnz_22908 = glam_release!(__active_22892_nnz_22908, glam_args)
                                if __active_22892_to_sparse_22907[]
                                    __active_22892_to_sparse_22907 = glam_release!(__active_22892_to_sparse_22907, glam_args)
                                    __active_22892_alt_22903 = glam_release!(__active_22892_alt_22903, glam_args)
                                    __active_22892_alt_22903 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22892, 0), ))
                                    (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_use_dense_22906, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_34218d2b89d84a89b393b55bf5ae0f69(_active_22892, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_use_dense_22906, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, __active_22892_alt_22903, finch_size(_active_22892, 0))
                                else
                                    __active_22892_to_sparse_22907 = glam_release!(__active_22892_to_sparse_22907, glam_args)
                                end
                            else
                                __active_22892_in_dense_22905 = glam_release!(__active_22892_in_dense_22905, glam_args)
                                __active_22892_alt_22903 = glam_release!(__active_22892_alt_22903, glam_args)
                                __active_22892_alt_22903 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22859, 0), ))
                                (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_7ffebba4048e4b0ba28b81a46023f928(_D_bucket_prev_22859, _D_bucket_22858, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, __active_22892_alt_22903, finch_size(_D_bucket_prev_22859, 0))
                                __active_22892_stored_22909 = glam_dimension_size(__active_22892_alt_22903, 0)
                                __active_22892_use_dense_22906 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_use_dense_22906, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_f20d8132d9c74b80999ba01b2df579fe(__active_22892_stored_22909, __active_22892_alt_22903, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, __active_22892_use_dense_22906)
                                __active_22892_stored_22909 = glam_release!(__active_22892_stored_22909, glam_args)
                                if __active_22892_use_dense_22906[]
                                    _active_22892 = glam_release!(_active_22892, glam_args)
                                    _active_22892 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_22892_alt_22903, 0), ))
                                    (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_use_dense_22906, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_aba8e2a2e451485dace0333ec8fbbe44(__active_22892_alt_22903, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_use_dense_22906, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, _active_22892, finch_size(__active_22892_alt_22903, 0))
                                end
                            end
                            __active_22892_in_dense_22905 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, __active_22892_use_dense_22906, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_4e56235bcbc5412abe86c5c62cdd7271(__active_22892_use_dense_22906, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, __active_22892_in_dense_22905)
                            if __active_22892_use_dense_22906[]
                                __active_22892_use_dense_22906 = glam_release!(__active_22892_use_dense_22906, glam_args)
                                _push_pull_cost_22958 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_cost_22959 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_condition_22960 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _push_pull_condition_22960, _start_22857, D, G, ) = kernel_8b918cc2b35342ec887952c91cec660d(_active_22892, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, __G_T_22955_stored_22956, G, _G_stored_22945, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, _push_pull_cost_22958, _push_pull_cost_22959, _push_pull_condition_22960, finch_size(_active_22892, 0))
                                _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                                _push_pull_cost_22958 = glam_release!(_push_pull_cost_22958, glam_args)
                                _push_pull_cost_22959 = glam_release!(_push_pull_cost_22959, glam_args)
                                if _push_pull_condition_22960[]
                                    _push_pull_condition_22960 = glam_release!(_push_pull_condition_22960, glam_args)
                                    _D_reached_22874 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_22943, 0), ))
                                    _short_circuit_24267 = Finch.ShortCircuitScalar{Inf, Float64}()
                                    (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _D_reached_22874, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_f74eea5f06cf4001844b38097c88663d(_active_22892, _G_T_22943, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _G_stored_22945, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, _D_reached_22874, _short_circuit_24267, finch_size(_active_22892, 0), finch_size(_G_T_22943, 0))
                                    _short_circuit_24267 = glam_release!(_short_circuit_24267, glam_args)
                                else
                                    _push_pull_condition_22960 = glam_release!(_push_pull_condition_22960, glam_args)
                                    _D_reached_22874 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                    (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _D_reached_22874, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_01b90febe4a0427ea21f65af3850c552(_active_22892, G, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, _D_reached_22874, finch_size(_active_22892, 0), finch_size(G, 1))
                                end
                            else
                                __active_22892_use_dense_22906 = glam_release!(__active_22892_use_dense_22906, glam_args)
                                (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_483f6d67ef234acc80a3ee99dec4dfa8(__active_22892_alt_22903, _D_bucket_22858, _D_bucket_prev_22859, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_in_dense_22905, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, finch_size(__active_22892_alt_22903, 0))
                                _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                                ___active_22892_alt_22903_stored_22962 = glam_dimension_size(__active_22892_alt_22903, 0)
                                _push_pull_cost_22965 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_cost_22966 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_condition_22967 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _push_pull_condition_22967, _start_22857, D, G, ) = kernel_2bb8b626e7cc4fbf8f605db5eb5ccb94(_G_T_22943, ___active_22892_alt_22903_stored_22962, __G_T_22961_stored_22963, G, _G_stored_22945, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, _push_pull_cost_22965, _push_pull_cost_22966, _push_pull_condition_22967)
                                ___active_22892_alt_22903_stored_22962 = glam_release!(___active_22892_alt_22903_stored_22962, glam_args)
                                _push_pull_cost_22965 = glam_release!(_push_pull_cost_22965, glam_args)
                                _push_pull_cost_22966 = glam_release!(_push_pull_cost_22966, glam_args)
                                if _push_pull_condition_22967[]
                                    _push_pull_condition_22967 = glam_release!(_push_pull_condition_22967, glam_args)
                                    _D_reached_22874 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_22943, 0), ))
                                    _short_circuit_24414 = Finch.ShortCircuitScalar{Inf, Float64}()
                                    (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _D_reached_22874, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_d8e5702d0f6245cb9eb00a41508de5b8(__active_22892_alt_22903, _G_T_22943, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_in_dense_22905, _D_bucket_prev_22859, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, _D_reached_22874, _short_circuit_24414, finch_size(__active_22892_alt_22903, 0), finch_size(_G_T_22943, 0))
                                    _short_circuit_24414 = glam_release!(_short_circuit_24414, glam_args)
                                else
                                    _push_pull_condition_22967 = glam_release!(_push_pull_condition_22967, glam_args)
                                    _D_reached_22874 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                    (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_prev_22859, _D_reached_22874, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_aab65920ca1a4ae8bf0305534b7fa5b7(__active_22892_alt_22903, G, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_in_dense_22905, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, _D_reached_22874, finch_size(__active_22892_alt_22903, 0), finch_size(G, 1))
                                end
                            end
                            _D_bucket_22858 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_22871 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_22876 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _D_bucket_22858, _D_bucket_prev_22859, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _condition_22876, _delta_22856, _hi_22873, _lo_22872, _start_22857, D, G, ) = kernel_f2da0bb343c14afc9a30ec23c10343a8(D, _D_reached_22874, _lo_22872, _hi_22873, _D_bucket_prev_22859, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_dense_22905, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _start_22857, G, _D_bucket_22858, _count_22871, _condition_22876, finch_size(D, 0), finch_size(_D_reached_22874, 0), finch_size(_D_bucket_22858, 0))
                            _D_reached_22874 = glam_release!(_D_reached_22874, glam_args)
                            _count_22871 = glam_release!(_count_22871, glam_args)
                        end
                        _condition_22876 = glam_release!(_condition_22876, glam_args)
                        break
                    end
                    _condition_22876 = glam_release!(_condition_22876, glam_args)
                    __active_22892_in_alt_22910 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, __active_22892_in_alt_22910, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _start_22857, D, G, ) = kernel_18631fe04aff41afa37f928a6f90fbf1(__active_22892_in_dense_22905, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, __active_22892_alt_22903, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _start_22857, D, G, __active_22892_in_alt_22910)
                    __active_22892_in_dense_22905 = glam_release!(__active_22892_in_dense_22905, glam_args)
                    _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                    _D_bucket_prev_22859 = glam_release!(_D_bucket_prev_22859, glam_args)
                    _hi_22873 = glam_release!(_hi_22873, glam_args)
                    _lo_22872 = glam_release!(_lo_22872, glam_args)
                    if __active_22892_in_alt_22910[]
                        __active_22892_in_alt_22910 = glam_release!(__active_22892_in_alt_22910, glam_args)
                        _active_22892 = glam_release!(_active_22892, glam_args)
                        _active_22892 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_22892_alt_22903, 0), ))
                        (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _delta_22856, _start_22857, D, G, ) = kernel_1de406128f934a81b08fe0c6280501b8(__active_22892_alt_22903, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _G_T_22943, _G_stored_22945, _bucket_22869, _delta_22856, _start_22857, D, G, _active_22892, finch_size(__active_22892_alt_22903, 0))
                        __active_22892_alt_22903 = glam_release!(__active_22892_alt_22903, glam_args)
                    else
                        __active_22892_in_alt_22910 = glam_release!(__active_22892_in_alt_22910, glam_args)
                        __active_22892_alt_22903 = glam_release!(__active_22892_alt_22903, glam_args)
                    end
                    break
                end
                _condition_22876 = glam_release!(_condition_22876, glam_args)
                _remaining_22870 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_22877 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _G_T_22943, _G_stored_22945, _active_22892, _bucket_22869, _condition_22877, _delta_22856, _start_22857, D, G, ) = kernel_7abbf5dc968d47b086914ce400a88785(_bucket_22869, D, _start_22857, _delta_22856, __G_T_22943_stored_22944, __G_T_22949_stored_22950, __G_T_22955_stored_22956, __G_T_22961_stored_22963, _G_T_22943, _G_stored_22945, _active_22892, G, _remaining_22870, _condition_22877, finch_size(D, 0))
                _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                _hi_22873 = glam_release!(_hi_22873, glam_args)
                _lo_22872 = glam_release!(_lo_22872, glam_args)
                _remaining_22870 = glam_release!(_remaining_22870, glam_args)
            end
            _condition_22877 = glam_release!(_condition_22877, glam_args)
            __G_T_22943_stored_22944 = glam_release!(__G_T_22943_stored_22944, glam_args)
            __G_T_22949_stored_22950 = glam_release!(__G_T_22949_stored_22950, glam_args)
            __G_T_22955_stored_22956 = glam_release!(__G_T_22955_stored_22956, glam_args)
            __G_T_22961_stored_22963 = glam_release!(__G_T_22961_stored_22963, glam_args)
            _G_T_22943 = glam_release!(_G_T_22943, glam_args)
            _G_stored_22945 = glam_release!(_G_stored_22945, glam_args)
            _active_22892 = glam_release!(_active_22892, glam_args)
            _bucket_22869 = glam_release!(_bucket_22869, glam_args)
            _delta_22856 = glam_release!(_delta_22856, glam_args)
            _start_22857 = glam_release!(_start_22857, glam_args)
        else
            _condition_22889 = glam_release!(_condition_22889, glam_args)
            _G_L_22862 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_22865 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_22878 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_22879 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_22888 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_22865, _G_L_22862, _bucket_22878, _condition_22888, _delta_22856, _start_22857, D, ) = kernel_c337b6927e4a48899774764b70f21030(_delta_22856, G, _start_22857, D, _G_L_22862, _G_H_22865, _bucket_22878, _remaining_22879, _condition_22888, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
            _remaining_22879 = glam_release!(_remaining_22879, glam_args)
            while _condition_22888[]
                _condition_22888 = glam_release!(_condition_22888, glam_args)
                _lo_22881 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_22882 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_22858 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_22880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_22887 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_22858, _G_H_22865, _G_L_22862, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_ab1f18b2bd1b4398a012c0a7c0922313(_start_22857, _bucket_22878, _delta_22856, D, _G_H_22865, _G_L_22862, _lo_22881, _hi_22882, _D_bucket_22858, _count_22880, _condition_22887, finch_size(D, 0), finch_size(_D_bucket_22858, 0))
                _count_22880 = glam_release!(_count_22880, glam_args)
                while _condition_22887[]
                    _condition_22887 = glam_release!(_condition_22887, glam_args)
                    _D_bucket_prev_22859 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_22858, 0), ))
                    _init_arg_22900 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _bucket_22878, _delta_22856, _hi_22882, _init_arg_22900, _lo_22881, _start_22857, D, ) = kernel_769ec34306884496af384198cec58100(_D_bucket_22858, _G_H_22865, _G_L_22862, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _D_bucket_prev_22859, _init_arg_22900, finch_size(_D_bucket_22858, 0))
                    _active_22893 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22900[]))), Int(_init_arg_22900[])))
                    _init_arg_22900 = glam_release!(_init_arg_22900, glam_args)
                    _D_reached_22883 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_22858, 0), ))
                    _count_22880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_22887 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_22912 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _init_arg_22912, _lo_22881, _start_22857, D, ) = kernel_57f6c3fdf4f5440b984783a70be85cc0(_D_bucket_22858, _G_L_22862, D, _lo_22881, _hi_22882, _D_bucket_prev_22859, _active_22893, _G_H_22865, _bucket_22878, _delta_22856, _start_22857, _D_reached_22883, _count_22880, _condition_22887, _init_arg_22912, finch_size(_D_bucket_22858, 0), finch_size(_G_L_22862, 1), finch_size(D, 0), finch_size(_D_reached_22883, 0))
                    _D_reached_22883 = glam_release!(_D_reached_22883, glam_args)
                    _active_22893 = glam_release!(_active_22893, glam_args)
                    _count_22880 = glam_release!(_count_22880, glam_args)
                    __active_22893_alt_22911 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22912[]))), Int(_init_arg_22912[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_22912[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_22912 = glam_release!(_init_arg_22912, glam_args)
                    __active_22893_in_dense_22913 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_22893_alt_22911, __active_22893_in_dense_22913, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_ad6969082bff401390620fb58a64bcb2(__active_22893_alt_22911, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_in_dense_22913)
                    while _condition_22887[]
                        _condition_22887 = glam_release!(_condition_22887, glam_args)
                        _active_22893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_22859, 0), ))
                        _D_reached_22883 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22859, 0), ))
                        _count_22880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_22887 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_22893_alt_22911, __active_22893_in_dense_22913, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_289103171f694176b90f4f8196fa89f4(_D_bucket_prev_22859, _D_bucket_22858, _G_L_22862, D, _lo_22881, _hi_22882, __active_22893_alt_22911, __active_22893_in_dense_22913, _G_H_22865, _bucket_22878, _delta_22856, _start_22857, _active_22893, _D_reached_22883, _count_22880, _condition_22887, finch_size(_D_bucket_prev_22859, 0), finch_size(_D_bucket_22858, 0), finch_size(_G_L_22862, 1), finch_size(D, 0), finch_size(_active_22893, 0), finch_size(_D_reached_22883, 0))
                        _D_reached_22883 = glam_release!(_D_reached_22883, glam_args)
                        _count_22880 = glam_release!(_count_22880, glam_args)
                        while _condition_22887[]
                            _condition_22887 = glam_release!(_condition_22887, glam_args)
                            if __active_22893_in_dense_22913[]
                                __active_22893_in_dense_22913 = glam_release!(__active_22893_in_dense_22913, glam_args)
                                _active_22893 = glam_release!(_active_22893, glam_args)
                                _active_22893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_22859, 0), ))
                                __active_22893_nnz_22916 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                __active_22893_use_dense_22914 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_22893_to_sparse_22915 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_22893_alt_22911, __active_22893_to_sparse_22915, __active_22893_use_dense_22914, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_56c45315a5224498b1ce041bf03443ca(_D_bucket_prev_22859, _D_bucket_22858, __active_22893_alt_22911, _G_H_22865, _G_L_22862, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _active_22893, __active_22893_nnz_22916, __active_22893_use_dense_22914, __active_22893_to_sparse_22915, finch_size(_D_bucket_prev_22859, 0), finch_size(_active_22893, 0))
                                __active_22893_nnz_22916 = glam_release!(__active_22893_nnz_22916, glam_args)
                                if __active_22893_to_sparse_22915[]
                                    __active_22893_to_sparse_22915 = glam_release!(__active_22893_to_sparse_22915, glam_args)
                                    __active_22893_alt_22911 = glam_release!(__active_22893_alt_22911, glam_args)
                                    __active_22893_alt_22911 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22893, 0), ))
                                    (__active_22893_alt_22911, __active_22893_use_dense_22914, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_61f051a6053b4d38892f5ead79fbda9d(_active_22893, __active_22893_use_dense_22914, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_alt_22911, finch_size(_active_22893, 0))
                                else
                                    __active_22893_to_sparse_22915 = glam_release!(__active_22893_to_sparse_22915, glam_args)
                                end
                            else
                                __active_22893_in_dense_22913 = glam_release!(__active_22893_in_dense_22913, glam_args)
                                __active_22893_alt_22911 = glam_release!(__active_22893_alt_22911, glam_args)
                                __active_22893_alt_22911 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22859, 0), ))
                                (__active_22893_alt_22911, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_a2098a2d7fdc49f3abb74d2b4db3c8d3(_D_bucket_prev_22859, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_alt_22911, finch_size(_D_bucket_prev_22859, 0))
                                __active_22893_stored_22917 = glam_dimension_size(__active_22893_alt_22911, 0)
                                __active_22893_use_dense_22914 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_22893_alt_22911, __active_22893_use_dense_22914, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_f8224986fd2f4371ba700f3e983356f5(__active_22893_stored_22917, __active_22893_alt_22911, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_use_dense_22914)
                                __active_22893_stored_22917 = glam_release!(__active_22893_stored_22917, glam_args)
                                if __active_22893_use_dense_22914[]
                                    _active_22893 = glam_release!(_active_22893, glam_args)
                                    _active_22893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_22893_alt_22911, 0), ))
                                    (__active_22893_alt_22911, __active_22893_use_dense_22914, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_214a6a05588245c9bcea74612acef9ef(__active_22893_alt_22911, __active_22893_use_dense_22914, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _active_22893, finch_size(__active_22893_alt_22911, 0))
                                end
                            end
                            __active_22893_in_dense_22913 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_22893_alt_22911, __active_22893_in_dense_22913, __active_22893_use_dense_22914, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_78326a011b654eee99829b6d061ed9bf(__active_22893_use_dense_22914, __active_22893_alt_22911, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_in_dense_22913)
                            if __active_22893_use_dense_22914[]
                                __active_22893_use_dense_22914 = glam_release!(__active_22893_use_dense_22914, glam_args)
                                _D_reached_22883 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_22862, 1), ))
                                (__active_22893_alt_22911, __active_22893_in_dense_22913, _D_bucket_prev_22859, _D_reached_22883, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_41e333e73a6748ab9ab72b2f5de987ff(_active_22893, _D_bucket_22858, _D_bucket_prev_22859, _G_L_22862, __active_22893_alt_22911, __active_22893_in_dense_22913, _G_H_22865, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _D_reached_22883, finch_size(_active_22893, 0), finch_size(_G_L_22862, 1))
                                _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                            else
                                __active_22893_use_dense_22914 = glam_release!(__active_22893_use_dense_22914, glam_args)
                                _D_reached_22883 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_22862, 1), ))
                                (__active_22893_alt_22911, __active_22893_in_dense_22913, _D_bucket_prev_22859, _D_reached_22883, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_840b2b12c0b643849074c6f58c9da7ad(__active_22893_alt_22911, _D_bucket_22858, _D_bucket_prev_22859, _G_L_22862, __active_22893_in_dense_22913, _G_H_22865, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _D_reached_22883, finch_size(__active_22893_alt_22911, 0), finch_size(_G_L_22862, 1))
                                _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                            end
                            _D_bucket_22858 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_22880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_22887 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_22893_alt_22911, __active_22893_in_dense_22913, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_7e1896a01d454c90bcdd3c83cefb32cb(D, _D_reached_22883, _lo_22881, _hi_22882, _D_bucket_prev_22859, __active_22893_alt_22911, __active_22893_in_dense_22913, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _start_22857, _D_bucket_22858, _count_22880, _condition_22887, finch_size(D, 0), finch_size(_D_reached_22883, 0), finch_size(_D_bucket_22858, 0))
                            _D_reached_22883 = glam_release!(_D_reached_22883, glam_args)
                            _count_22880 = glam_release!(_count_22880, glam_args)
                        end
                        _condition_22887 = glam_release!(_condition_22887, glam_args)
                        break
                    end
                    _condition_22887 = glam_release!(_condition_22887, glam_args)
                    __active_22893_in_alt_22918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_22893_in_alt_22918, _G_H_22865, _G_L_22862, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_292c50f37ab244fb99a37d3910685334(__active_22893_in_dense_22913, _G_H_22865, _G_L_22862, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_in_alt_22918)
                    __active_22893_alt_22911 = glam_release!(__active_22893_alt_22911, glam_args)
                    __active_22893_in_dense_22913 = glam_release!(__active_22893_in_dense_22913, glam_args)
                    _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                    _D_bucket_prev_22859 = glam_release!(_D_bucket_prev_22859, glam_args)
                    _active_22893 = glam_release!(_active_22893, glam_args)
                    if __active_22893_in_alt_22918[]
                        __active_22893_in_alt_22918 = glam_release!(__active_22893_in_alt_22918, glam_args)
                    else
                        __active_22893_in_alt_22918 = glam_release!(__active_22893_in_alt_22918, glam_args)
                    end
                    break
                end
                _condition_22887 = glam_release!(_condition_22887, glam_args)
                _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                _D_bucket_22858 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_22858_prev_22894 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _init_arg_22901 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_22858_prev_22894, _D_bucket_22858, _G_H_22865, _G_L_22862, _bucket_22878, _delta_22856, _init_arg_22901, _start_22857, D, ) = kernel_6a8b358e350e4564b03c3bec3fa17b0b(D, _lo_22881, _hi_22882, _G_H_22865, _G_L_22862, _bucket_22878, _delta_22856, _start_22857, _D_bucket_22858, __D_bucket_22858_prev_22894, _init_arg_22901, finch_size(D, 0), finch_size(_D_bucket_22858, 0))
                _hi_22882 = glam_release!(_hi_22882, glam_args)
                _lo_22881 = glam_release!(_lo_22881, glam_args)
                _active_22895 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22901[]))), Int(_init_arg_22901[])))
                _init_arg_22901 = glam_release!(_init_arg_22901, glam_args)
                _D_reached_heavy_22885 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_22865, 1), ))
                _remaining_22879 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_22888 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_22899 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_22858_prev_22894, _G_H_22865, _G_L_22862, _active_22895, _bucket_22878, _condition_22888, _delta_22856, _init_arg_22899, _start_22857, D, ) = kernel_b130bbc665d2497fb544237e9aaec34f(_D_bucket_22858, _G_H_22865, D, _bucket_22878, _start_22857, _delta_22856, __D_bucket_22858_prev_22894, _G_L_22862, _active_22895, _D_reached_heavy_22885, _remaining_22879, _condition_22888, _init_arg_22899, finch_size(_D_bucket_22858, 0), finch_size(_G_H_22865, 1), finch_size(D, 0), finch_size(_D_reached_heavy_22885, 0))
                _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                _D_reached_heavy_22885 = glam_release!(_D_reached_heavy_22885, glam_args)
                _remaining_22879 = glam_release!(_remaining_22879, glam_args)
                _active_22893 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22899[]))), Int(_init_arg_22899[])))
                _init_arg_22899 = glam_release!(_init_arg_22899, glam_args)
                _init_arg_22928 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_22858_prev_22894, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _condition_22888, _delta_22856, _init_arg_22928, _start_22857, D, ) = kernel_687038c7b81540fda74c505ecf137938(_active_22895, __D_bucket_22858_prev_22894, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _condition_22888, _delta_22856, _start_22857, D, _init_arg_22928)
                _active_22895 = glam_release!(_active_22895, glam_args)
                __active_22895_alt_22927 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22928[]))), Int(_init_arg_22928[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_22928[])), Finch.PlusOneVector(Int64[])))
                _init_arg_22928 = glam_release!(_init_arg_22928, glam_args)
                __active_22895_in_dense_22929 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _condition_22888, _delta_22856, _start_22857, D, ) = kernel_eb13b676fd4a462a9798368f759f6238(__D_bucket_22858_prev_22894, __active_22895_alt_22927, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _condition_22888, _delta_22856, _start_22857, D, __active_22895_in_dense_22929)
                while _condition_22888[]
                    _condition_22888 = glam_release!(_condition_22888, glam_args)
                    _lo_22881 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_22882 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_22858 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_22880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_22887 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_be7cacd876494273bca49028ad0ed0e1(_start_22857, _bucket_22878, _delta_22856, D, __D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _lo_22881, _hi_22882, _D_bucket_22858, _count_22880, _condition_22887, finch_size(D, 0), finch_size(_D_bucket_22858, 0))
                    _count_22880 = glam_release!(_count_22880, glam_args)
                    while _condition_22887[]
                        _condition_22887 = glam_release!(_condition_22887, glam_args)
                        _D_bucket_prev_22859 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_22858, 0), ))
                        _D_reached_22883 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_22858, 0), ))
                        _count_22880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_22887 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_22920 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _D_bucket_prev_22859, _D_bucket_22858 = _D_bucket_22858, _D_bucket_prev_22859
                        (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _init_arg_22920, _lo_22881, _start_22857, D, ) = kernel_a70eed6fa86546e58793a678b6345b9b(_D_bucket_22858, _G_L_22862, D, _lo_22881, _hi_22882, _active_22893, __D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _bucket_22878, _delta_22856, _start_22857, _D_bucket_prev_22859, _D_reached_22883, _count_22880, _condition_22887, _init_arg_22920, finch_size(_D_bucket_22858, 0), finch_size(_G_L_22862, 1), finch_size(D, 0), finch_size(_D_bucket_prev_22859, 0), finch_size(_D_reached_22883, 0))
                        _D_reached_22883 = glam_release!(_D_reached_22883, glam_args)
                        _count_22880 = glam_release!(_count_22880, glam_args)
                        __active_22893_alt_22919 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22920[]))), Int(_init_arg_22920[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_22920[])), Finch.PlusOneVector(Int64[])))
                        _init_arg_22920 = glam_release!(_init_arg_22920, glam_args)
                        __active_22893_in_dense_22921 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_c642cf86b60d4759aee4cba2dcaf2bc6(__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_in_dense_22921)
                        while _condition_22887[]
                            _condition_22887 = glam_release!(_condition_22887, glam_args)
                            _active_22893 = glam_release!(_active_22893, glam_args)
                            _active_22893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_22859, 0), ))
                            _D_reached_22883 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22859, 0), ))
                            _count_22880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_22887 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_29be3a24d5274a5e9b456e731ec63918(_D_bucket_prev_22859, _D_bucket_22858, _G_L_22862, D, _lo_22881, _hi_22882, __D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _bucket_22878, _delta_22856, _start_22857, _active_22893, _D_reached_22883, _count_22880, _condition_22887, finch_size(_D_bucket_prev_22859, 0), finch_size(_D_bucket_22858, 0), finch_size(_G_L_22862, 1), finch_size(D, 0), finch_size(_active_22893, 0), finch_size(_D_reached_22883, 0))
                            _D_reached_22883 = glam_release!(_D_reached_22883, glam_args)
                            _count_22880 = glam_release!(_count_22880, glam_args)
                            while _condition_22887[]
                                _condition_22887 = glam_release!(_condition_22887, glam_args)
                                if __active_22893_in_dense_22921[]
                                    __active_22893_in_dense_22921 = glam_release!(__active_22893_in_dense_22921, glam_args)
                                    _active_22893 = glam_release!(_active_22893, glam_args)
                                    _active_22893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_22859, 0), ))
                                    __active_22893_nnz_22924 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    __active_22893_use_dense_22922 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_22893_to_sparse_22923 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_to_sparse_22923, __active_22893_use_dense_22922, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_0c65141bd5b144feab68e84eb170eaa8(_D_bucket_prev_22859, _D_bucket_22858, __D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _active_22893, __active_22893_nnz_22924, __active_22893_use_dense_22922, __active_22893_to_sparse_22923, finch_size(_D_bucket_prev_22859, 0), finch_size(_active_22893, 0))
                                    __active_22893_nnz_22924 = glam_release!(__active_22893_nnz_22924, glam_args)
                                    if __active_22893_to_sparse_22923[]
                                        __active_22893_to_sparse_22923 = glam_release!(__active_22893_to_sparse_22923, glam_args)
                                        __active_22893_alt_22919 = glam_release!(__active_22893_alt_22919, glam_args)
                                        __active_22893_alt_22919 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22893, 0), ))
                                        (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_use_dense_22922, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_1e7ff92086c34d5289936f0d19714ee4(_active_22893, __D_bucket_22858_prev_22894, __active_22893_use_dense_22922, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_alt_22919, finch_size(_active_22893, 0))
                                    else
                                        __active_22893_to_sparse_22923 = glam_release!(__active_22893_to_sparse_22923, glam_args)
                                    end
                                else
                                    __active_22893_in_dense_22921 = glam_release!(__active_22893_in_dense_22921, glam_args)
                                    __active_22893_alt_22919 = glam_release!(__active_22893_alt_22919, glam_args)
                                    __active_22893_alt_22919 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22859, 0), ))
                                    (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_1294963fdc98496e862e5cb0420d2a83(_D_bucket_prev_22859, _D_bucket_22858, __D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_alt_22919, finch_size(_D_bucket_prev_22859, 0))
                                    __active_22893_stored_22925 = glam_dimension_size(__active_22893_alt_22919, 0)
                                    __active_22893_use_dense_22922 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_use_dense_22922, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_a225fd28187d4bcc95214c4114fdf226(__active_22893_stored_22925, __active_22893_alt_22919, __D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_use_dense_22922)
                                    __active_22893_stored_22925 = glam_release!(__active_22893_stored_22925, glam_args)
                                    if __active_22893_use_dense_22922[]
                                        _active_22893 = glam_release!(_active_22893, glam_args)
                                        _active_22893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_22893_alt_22919, 0), ))
                                        (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_use_dense_22922, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_fcf8a3add9544092bb59ace0beab1b0a(__active_22893_alt_22919, __D_bucket_22858_prev_22894, __active_22893_use_dense_22922, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _active_22893, finch_size(__active_22893_alt_22919, 0))
                                    end
                                end
                                __active_22893_in_dense_22921 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22893_use_dense_22922, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_edad81e95aab4aae8e4315a1f78cc9a3(__active_22893_use_dense_22922, __D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_in_dense_22921)
                                if __active_22893_use_dense_22922[]
                                    __active_22893_use_dense_22922 = glam_release!(__active_22893_use_dense_22922, glam_args)
                                    _D_reached_22883 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_22862, 1), ))
                                    (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_prev_22859, _D_reached_22883, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_44f6f57d4c2f415aa738fa0ff4f0fc88(_active_22893, _D_bucket_22858, _D_bucket_prev_22859, _G_L_22862, __D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _D_reached_22883, finch_size(_active_22893, 0), finch_size(_G_L_22862, 1))
                                    _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                                else
                                    __active_22893_use_dense_22922 = glam_release!(__active_22893_use_dense_22922, glam_args)
                                    _D_reached_22883 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_22862, 1), ))
                                    (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_prev_22859, _D_reached_22883, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_5800d1d9da5a4c8da3aa8db0af781661(__active_22893_alt_22919, _D_bucket_22858, _D_bucket_prev_22859, _G_L_22862, __D_bucket_22858_prev_22894, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _D_reached_22883, finch_size(__active_22893_alt_22919, 0), finch_size(_G_L_22862, 1))
                                    _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                                end
                                _D_bucket_22858 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                _count_22880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_22887 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_f99944d97a764e3fb39372771f38370a(D, _D_reached_22883, _lo_22881, _hi_22882, _D_bucket_prev_22859, __D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _start_22857, _D_bucket_22858, _count_22880, _condition_22887, finch_size(D, 0), finch_size(_D_reached_22883, 0), finch_size(_D_bucket_22858, 0))
                                _D_reached_22883 = glam_release!(_D_reached_22883, glam_args)
                                _count_22880 = glam_release!(_count_22880, glam_args)
                            end
                            _condition_22887 = glam_release!(_condition_22887, glam_args)
                            break
                        end
                        _condition_22887 = glam_release!(_condition_22887, glam_args)
                        __active_22893_in_alt_22926 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_alt_22926, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_c835651264644f3799059afbbacb7a82(__active_22893_in_dense_22921, __D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_in_alt_22926)
                        __active_22893_in_dense_22921 = glam_release!(__active_22893_in_dense_22921, glam_args)
                        _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                        _D_bucket_prev_22859 = glam_release!(_D_bucket_prev_22859, glam_args)
                        if __active_22893_in_alt_22926[]
                            __active_22893_in_alt_22926 = glam_release!(__active_22893_in_alt_22926, glam_args)
                            _active_22893 = glam_release!(_active_22893, glam_args)
                            _active_22893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_22893_alt_22919, 0), ))
                            (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_44bdfc72460344b0b406213d0d8f8253(__active_22893_alt_22919, __D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _active_22893, finch_size(__active_22893_alt_22919, 0))
                            __active_22893_alt_22919 = glam_release!(__active_22893_alt_22919, glam_args)
                        else
                            __active_22893_in_alt_22926 = glam_release!(__active_22893_in_alt_22926, glam_args)
                            __active_22893_alt_22919 = glam_release!(__active_22893_alt_22919, glam_args)
                        end
                        break
                    end
                    _condition_22887 = glam_release!(_condition_22887, glam_args)
                    _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                    _D_bucket_22858 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _active_22895 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_heavy_22885 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _remaining_22879 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_22888 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _condition_22888, _delta_22856, _start_22857, D, ) = kernel_736392b7bea34b16a887dcf5185c60db(D, _lo_22881, _hi_22882, __D_bucket_22858_prev_22894, _G_H_22865, _bucket_22878, _start_22857, _delta_22856, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_L_22862, _active_22893, _D_bucket_22858, _active_22895, _D_reached_heavy_22885, _remaining_22879, _condition_22888, finch_size(D, 0), finch_size(__D_bucket_22858_prev_22894, 0), finch_size(_G_H_22865, 1), finch_size(_active_22895, 0), finch_size(_D_reached_heavy_22885, 0))
                    _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                    _D_reached_heavy_22885 = glam_release!(_D_reached_heavy_22885, glam_args)
                    _hi_22882 = glam_release!(_hi_22882, glam_args)
                    _lo_22881 = glam_release!(_lo_22881, glam_args)
                    _remaining_22879 = glam_release!(_remaining_22879, glam_args)
                    while _condition_22888[]
                        _condition_22888 = glam_release!(_condition_22888, glam_args)
                        _lo_22881 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_22882 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_22858 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _count_22880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_22887 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_3a40d7c6ad2e4b8c909d5c9724aa7b60(_start_22857, _bucket_22878, _delta_22856, D, __D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _lo_22881, _hi_22882, _D_bucket_22858, _count_22880, _condition_22887, finch_size(D, 0), finch_size(_D_bucket_22858, 0))
                        _count_22880 = glam_release!(_count_22880, glam_args)
                        while _condition_22887[]
                            _condition_22887 = glam_release!(_condition_22887, glam_args)
                            _D_bucket_prev_22859 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_22858, 0), ))
                            _D_reached_22883 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_22858, 0), ))
                            _count_22880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_22887 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_22920 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _D_bucket_prev_22859, _D_bucket_22858 = _D_bucket_22858, _D_bucket_prev_22859
                            (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _init_arg_22920, _lo_22881, _start_22857, D, ) = kernel_009862e852d34632b360b038d58ca0b0(_D_bucket_22858, _G_L_22862, D, _lo_22881, _hi_22882, _active_22893, __D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _active_22895, _bucket_22878, _delta_22856, _start_22857, _D_bucket_prev_22859, _D_reached_22883, _count_22880, _condition_22887, _init_arg_22920, finch_size(_D_bucket_22858, 0), finch_size(_G_L_22862, 1), finch_size(D, 0), finch_size(_D_bucket_prev_22859, 0), finch_size(_D_reached_22883, 0))
                            _D_reached_22883 = glam_release!(_D_reached_22883, glam_args)
                            _count_22880 = glam_release!(_count_22880, glam_args)
                            __active_22893_alt_22919 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22920[]))), Int(_init_arg_22920[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_22920[])), Finch.PlusOneVector(Int64[])))
                            _init_arg_22920 = glam_release!(_init_arg_22920, glam_args)
                            __active_22893_in_dense_22921 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_bca3f6e106534bdf8189ab6787a1757e(__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_in_dense_22921)
                            while _condition_22887[]
                                _condition_22887 = glam_release!(_condition_22887, glam_args)
                                _active_22893 = glam_release!(_active_22893, glam_args)
                                _active_22893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_22859, 0), ))
                                _D_reached_22883 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22859, 0), ))
                                _count_22880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_22887 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_4a38625507294023af5ac405a26ab123(_D_bucket_prev_22859, _D_bucket_22858, _G_L_22862, D, _lo_22881, _hi_22882, __D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _active_22895, _bucket_22878, _delta_22856, _start_22857, _active_22893, _D_reached_22883, _count_22880, _condition_22887, finch_size(_D_bucket_prev_22859, 0), finch_size(_D_bucket_22858, 0), finch_size(_G_L_22862, 1), finch_size(D, 0), finch_size(_active_22893, 0), finch_size(_D_reached_22883, 0))
                                _D_reached_22883 = glam_release!(_D_reached_22883, glam_args)
                                _count_22880 = glam_release!(_count_22880, glam_args)
                                while _condition_22887[]
                                    _condition_22887 = glam_release!(_condition_22887, glam_args)
                                    if __active_22893_in_dense_22921[]
                                        __active_22893_in_dense_22921 = glam_release!(__active_22893_in_dense_22921, glam_args)
                                        _active_22893 = glam_release!(_active_22893, glam_args)
                                        _active_22893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_22859, 0), ))
                                        __active_22893_nnz_22924 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                        __active_22893_use_dense_22922 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_22893_to_sparse_22923 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_to_sparse_22923, __active_22893_use_dense_22922, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_4c4287348db845a69532d3458498e4eb(_D_bucket_prev_22859, _D_bucket_22858, __D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _active_22893, __active_22893_nnz_22924, __active_22893_use_dense_22922, __active_22893_to_sparse_22923, finch_size(_D_bucket_prev_22859, 0), finch_size(_active_22893, 0))
                                        __active_22893_nnz_22924 = glam_release!(__active_22893_nnz_22924, glam_args)
                                        if __active_22893_to_sparse_22923[]
                                            __active_22893_to_sparse_22923 = glam_release!(__active_22893_to_sparse_22923, glam_args)
                                            __active_22893_alt_22919 = glam_release!(__active_22893_alt_22919, glam_args)
                                            __active_22893_alt_22919 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22893, 0), ))
                                            (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_use_dense_22922, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_4ce4336ecd4a4cecbe7c8dd5a3d66485(_active_22893, __D_bucket_22858_prev_22894, __active_22893_use_dense_22922, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_alt_22919, finch_size(_active_22893, 0))
                                        else
                                            __active_22893_to_sparse_22923 = glam_release!(__active_22893_to_sparse_22923, glam_args)
                                        end
                                    else
                                        __active_22893_in_dense_22921 = glam_release!(__active_22893_in_dense_22921, glam_args)
                                        __active_22893_alt_22919 = glam_release!(__active_22893_alt_22919, glam_args)
                                        __active_22893_alt_22919 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_22859, 0), ))
                                        (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_972722373ee248d2b7d6653985763874(_D_bucket_prev_22859, _D_bucket_22858, __D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_alt_22919, finch_size(_D_bucket_prev_22859, 0))
                                        __active_22893_stored_22925 = glam_dimension_size(__active_22893_alt_22919, 0)
                                        __active_22893_use_dense_22922 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_use_dense_22922, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_273b24b3c4104fde8bb67899781d06a7(__active_22893_stored_22925, __active_22893_alt_22919, __D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_use_dense_22922)
                                        __active_22893_stored_22925 = glam_release!(__active_22893_stored_22925, glam_args)
                                        if __active_22893_use_dense_22922[]
                                            _active_22893 = glam_release!(_active_22893, glam_args)
                                            _active_22893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_22893_alt_22919, 0), ))
                                            (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_use_dense_22922, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_7b6d148abd634629ba7a6c9d0b099dc4(__active_22893_alt_22919, __D_bucket_22858_prev_22894, __active_22893_use_dense_22922, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _active_22893, finch_size(__active_22893_alt_22919, 0))
                                        end
                                    end
                                    __active_22893_in_dense_22921 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22893_use_dense_22922, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_fdb4ab1bec0746b3830749531312e47c(__active_22893_use_dense_22922, __D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_in_dense_22921)
                                    if __active_22893_use_dense_22922[]
                                        __active_22893_use_dense_22922 = glam_release!(__active_22893_use_dense_22922, glam_args)
                                        _D_reached_22883 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_22862, 1), ))
                                        (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_prev_22859, _D_reached_22883, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_c65fd5eff2d74d8f93bdaddb811c3d0d(_active_22893, _D_bucket_22858, _D_bucket_prev_22859, _G_L_22862, __D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _D_reached_22883, finch_size(_active_22893, 0), finch_size(_G_L_22862, 1))
                                        _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                                    else
                                        __active_22893_use_dense_22922 = glam_release!(__active_22893_use_dense_22922, glam_args)
                                        _D_reached_22883 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_22862, 1), ))
                                        (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_prev_22859, _D_reached_22883, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_2763a6c6c2914790a56428c254055bd1(__active_22893_alt_22919, _D_bucket_22858, _D_bucket_prev_22859, _G_L_22862, __D_bucket_22858_prev_22894, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _D_reached_22883, finch_size(__active_22893_alt_22919, 0), finch_size(_G_L_22862, 1))
                                        _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                                    end
                                    _D_bucket_22858 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                    _count_22880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    _condition_22887 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _D_bucket_prev_22859, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _condition_22887, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_5fc176cc8c8b4d999c828e5ad87db4a7(D, _D_reached_22883, _lo_22881, _hi_22882, _D_bucket_prev_22859, __D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_dense_22921, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, _D_bucket_22858, _count_22880, _condition_22887, finch_size(D, 0), finch_size(_D_reached_22883, 0), finch_size(_D_bucket_22858, 0))
                                    _D_reached_22883 = glam_release!(_D_reached_22883, glam_args)
                                    _count_22880 = glam_release!(_count_22880, glam_args)
                                end
                                _condition_22887 = glam_release!(_condition_22887, glam_args)
                                break
                            end
                            _condition_22887 = glam_release!(_condition_22887, glam_args)
                            __active_22893_in_alt_22926 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22893_in_alt_22926, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_2a52652df5344447896d040666000521(__active_22893_in_dense_22921, __D_bucket_22858_prev_22894, __active_22893_alt_22919, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, __active_22893_in_alt_22926)
                            __active_22893_in_dense_22921 = glam_release!(__active_22893_in_dense_22921, glam_args)
                            _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                            _D_bucket_prev_22859 = glam_release!(_D_bucket_prev_22859, glam_args)
                            if __active_22893_in_alt_22926[]
                                __active_22893_in_alt_22926 = glam_release!(__active_22893_in_alt_22926, glam_args)
                                _active_22893 = glam_release!(_active_22893, glam_args)
                                _active_22893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_22893_alt_22919, 0), ))
                                (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, ) = kernel_3a41be8032124778848615be87edb710(__active_22893_alt_22919, __D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22895, _bucket_22878, _delta_22856, _hi_22882, _lo_22881, _start_22857, D, _active_22893, finch_size(__active_22893_alt_22919, 0))
                                __active_22893_alt_22919 = glam_release!(__active_22893_alt_22919, glam_args)
                            else
                                __active_22893_in_alt_22926 = glam_release!(__active_22893_in_alt_22926, glam_args)
                                __active_22893_alt_22919 = glam_release!(__active_22893_alt_22919, glam_args)
                            end
                            break
                        end
                        _condition_22887 = glam_release!(_condition_22887, glam_args)
                        _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                        _D_bucket_22858 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, D, ) = kernel_e0afd3204a774efc99b74c49cf9be65c(D, _lo_22881, _hi_22882, __D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, _D_bucket_22858, finch_size(D, 0))
                        _hi_22882 = glam_release!(_hi_22882, glam_args)
                        _lo_22881 = glam_release!(_lo_22881, glam_args)
                        if __active_22895_in_dense_22929[]
                            __active_22895_in_dense_22929 = glam_release!(__active_22895_in_dense_22929, glam_args)
                            _active_22895 = glam_release!(_active_22895, glam_args)
                            _active_22895 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_22858_prev_22894, 0), ))
                            __active_22895_nnz_22932 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            __active_22895_use_dense_22930 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_22895_to_sparse_22931 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_to_sparse_22931, __active_22895_use_dense_22930, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, D, ) = kernel_fee9327d2fce40aab9a533b030008610(__D_bucket_22858_prev_22894, _D_bucket_22858, __active_22895_alt_22927, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _start_22857, D, _active_22895, __active_22895_nnz_22932, __active_22895_use_dense_22930, __active_22895_to_sparse_22931, finch_size(__D_bucket_22858_prev_22894, 0), finch_size(_active_22895, 0))
                            __active_22895_nnz_22932 = glam_release!(__active_22895_nnz_22932, glam_args)
                            if __active_22895_to_sparse_22931[]
                                __active_22895_to_sparse_22931 = glam_release!(__active_22895_to_sparse_22931, glam_args)
                                __active_22895_alt_22927 = glam_release!(__active_22895_alt_22927, glam_args)
                                __active_22895_alt_22927 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22895, 0), ))
                                (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_use_dense_22930, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, D, ) = kernel_3c4e342100d74beead937d1aca51f50b(_active_22895, __D_bucket_22858_prev_22894, __active_22895_use_dense_22930, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _start_22857, D, __active_22895_alt_22927, finch_size(_active_22895, 0))
                            else
                                __active_22895_to_sparse_22931 = glam_release!(__active_22895_to_sparse_22931, glam_args)
                            end
                        else
                            __active_22895_in_dense_22929 = glam_release!(__active_22895_in_dense_22929, glam_args)
                            __active_22895_alt_22927 = glam_release!(__active_22895_alt_22927, glam_args)
                            __active_22895_alt_22927 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_22858_prev_22894, 0), ))
                            (__D_bucket_22858_prev_22894, __active_22895_alt_22927, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, D, ) = kernel_45a6f55cb4754592850c90dde7d2b095(__D_bucket_22858_prev_22894, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, D, __active_22895_alt_22927, finch_size(__D_bucket_22858_prev_22894, 0))
                            __active_22895_stored_22933 = glam_dimension_size(__active_22895_alt_22927, 0)
                            __active_22895_use_dense_22930 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_use_dense_22930, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, D, ) = kernel_a15fd95f55be4f3694708cebf365941d(__active_22895_stored_22933, __active_22895_alt_22927, __D_bucket_22858_prev_22894, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, D, __active_22895_use_dense_22930)
                            __active_22895_stored_22933 = glam_release!(__active_22895_stored_22933, glam_args)
                            if __active_22895_use_dense_22930[]
                                _active_22895 = glam_release!(_active_22895, glam_args)
                                _active_22895 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_22895_alt_22927, 0), ))
                                (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_use_dense_22930, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, D, ) = kernel_fe518edd9d494d44b0b2144707fb69b4(__active_22895_alt_22927, __D_bucket_22858_prev_22894, __active_22895_use_dense_22930, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _start_22857, D, _active_22895, finch_size(__active_22895_alt_22927, 0))
                            end
                        end
                        __active_22895_in_dense_22929 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, __active_22895_use_dense_22930, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, D, ) = kernel_d4612a995fe54227a2d519c30a7ed664(__active_22895_use_dense_22930, __D_bucket_22858_prev_22894, __active_22895_alt_22927, _D_bucket_22858, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, D, __active_22895_in_dense_22929)
                        if __active_22895_use_dense_22930[]
                            __active_22895_use_dense_22930 = glam_release!(__active_22895_use_dense_22930, glam_args)
                            _D_reached_heavy_22885 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_22865, 1), ))
                            (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_reached_heavy_22885, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, D, ) = kernel_695738a004364873881c840e24dde807(_active_22895, _D_bucket_22858, __D_bucket_22858_prev_22894, _G_H_22865, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_L_22862, _active_22893, _bucket_22878, _delta_22856, _start_22857, D, _D_reached_heavy_22885, finch_size(_active_22895, 0), finch_size(_G_H_22865, 1))
                            _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                        else
                            __active_22895_use_dense_22930 = glam_release!(__active_22895_use_dense_22930, glam_args)
                            _D_reached_heavy_22885 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_22865, 1), ))
                            (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _D_reached_heavy_22885, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, D, ) = kernel_1597ead456a040f7b483a1865adcc267(__active_22895_alt_22927, _D_bucket_22858, __D_bucket_22858_prev_22894, _G_H_22865, __active_22895_in_dense_22929, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _delta_22856, _start_22857, D, _D_reached_heavy_22885, finch_size(__active_22895_alt_22927, 0), finch_size(_G_H_22865, 1))
                            _D_bucket_22858 = glam_release!(_D_bucket_22858, glam_args)
                        end
                        _remaining_22879 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_22888 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _bucket_22878, _condition_22888, _delta_22856, _start_22857, D, ) = kernel_daf748683bb14982877f3f52b08fae52(D, _D_reached_heavy_22885, _bucket_22878, _start_22857, _delta_22856, __D_bucket_22858_prev_22894, __active_22895_alt_22927, __active_22895_in_dense_22929, _G_H_22865, _G_L_22862, _active_22893, _active_22895, _remaining_22879, _condition_22888, finch_size(D, 0), finch_size(_D_reached_heavy_22885, 0))
                        _D_reached_heavy_22885 = glam_release!(_D_reached_heavy_22885, glam_args)
                        _remaining_22879 = glam_release!(_remaining_22879, glam_args)
                    end
                    _condition_22888 = glam_release!(_condition_22888, glam_args)
                    break
                end
                _condition_22888 = glam_release!(_condition_22888, glam_args)
                __active_22895_in_alt_22934 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_22895_in_alt_22934, D, ) = kernel_6fb38a019e624b3fb6519d148a429eea(__active_22895_in_dense_22929, D, __active_22895_in_alt_22934)
                __D_bucket_22858_prev_22894 = glam_release!(__D_bucket_22858_prev_22894, glam_args)
                __active_22895_alt_22927 = glam_release!(__active_22895_alt_22927, glam_args)
                __active_22895_in_dense_22929 = glam_release!(__active_22895_in_dense_22929, glam_args)
                _G_H_22865 = glam_release!(_G_H_22865, glam_args)
                _G_L_22862 = glam_release!(_G_L_22862, glam_args)
                _active_22893 = glam_release!(_active_22893, glam_args)
                _active_22895 = glam_release!(_active_22895, glam_args)
                _bucket_22878 = glam_release!(_bucket_22878, glam_args)
                _delta_22856 = glam_release!(_delta_22856, glam_args)
                _start_22857 = glam_release!(_start_22857, glam_args)
                if __active_22895_in_alt_22934[]
                    __active_22895_in_alt_22934 = glam_release!(__active_22895_in_alt_22934, glam_args)
                else
                    __active_22895_in_alt_22934 = glam_release!(__active_22895_in_alt_22934, glam_args)
                end
                break
            end
            _condition_22888 = glam_release!(_condition_22888, glam_args)
            _G_H_22865 = glam_release!(_G_H_22865, glam_args)
            _G_L_22862 = glam_release!(_G_L_22862, glam_args)
            _bucket_22878 = glam_release!(_bucket_22878, glam_args)
            _delta_22856 = glam_release!(_delta_22856, glam_args)
            _start_22857 = glam_release!(_start_22857, glam_args)
        end
    else
        _condition_22891 = glam_release!(_condition_22891, glam_args)
        _changed_23055 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (___active_22897_alt_22935_stored_22975, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _changed_23055, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, ) = kernel_189ddc98883049b49096a92a88c6edb1(___active_22897_alt_22935_stored_22975, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, _changed_23055)
        while _changed_23055[]
            _changed_23055 = glam_release!(_changed_23055, glam_args)
            _D_prev_22896 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_22902 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (___active_22897_alt_22935_stored_22975, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _D_prev_22896, _init_arg_22902, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, ) = kernel_474da88cf54349f28ff291135f12edcf(D, ___active_22897_alt_22935_stored_22975, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, G, _D_prev_22896, _init_arg_22902, finch_size(D, 0))
            _active_22897 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22902[]))), Int(_init_arg_22902[])))
            _init_arg_22902 = glam_release!(_init_arg_22902, glam_args)
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_22936 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (___active_22897_alt_22935_stored_22975, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _D_prev_22896, _init_arg_22936, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, ) = kernel_976b0c7340ba4dc59dd2b8711a9a719a(D, G, _active_22897, ___active_22897_alt_22935_stored_22975, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _D_prev_22896, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D_new, _init_arg_22936, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _active_22897 = glam_release!(_active_22897, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_22897_alt_22935 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22936[]))), Int(_init_arg_22936[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_22936[])), Finch.PlusOneVector(Int64[])))
            _init_arg_22936 = glam_release!(_init_arg_22936, glam_args)
            __active_22897_in_dense_22937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_23021 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (___active_22897_alt_22935_stored_22975, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _D_prev_22896, _changed_23021, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, ) = kernel_7cde1164a8b1415292294192f8a1a9bd(___active_22897_alt_22935_stored_22975, __active_22897_alt_22935, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _D_prev_22896, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, __active_22897_in_dense_22937, _changed_23021)
            while _changed_23021[]
                _changed_23021 = glam_release!(_changed_23021, glam_args)
                _active_22897 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_22896, 0), ))
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_22896, 0), ))
                (___active_22897_alt_22935_stored_22975, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _D_prev_22896, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, D_new, G, ) = kernel_190f619397584a6795b50d2f33069006(_D_prev_22896, D, G, ___active_22897_alt_22935_stored_22975, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, _active_22897, D_new, finch_size(_D_prev_22896, 0), finch_size(G, 1), finch_size(_active_22897, 0), finch_size(D_new, 0))
                _G_T_22968 = glam_transpose(G, (1, 0,))
                _G_stored_22970 = glam_dimension_size(G, 1)
                __G_T_22968_stored_22969 = glam_dimension_size(_G_T_22968, 1)
                __G_T_22974_stored_22976 = glam_dimension_size(_G_T_22968, 1)
                _changed_22981 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___active_22897_alt_22935_stored_22975, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _D_prev_22896, _G_T_22968, _G_stored_22970, _active_22897, _changed_22981, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, D_new, G, ) = kernel_48014b34525a45b6be2a072c8bd9c5b2(___active_22897_alt_22935_stored_22975, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _D_prev_22896, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, D_new, G, _changed_22981)
                while _changed_22981[]
                    _changed_22981 = glam_release!(_changed_22981, glam_args)
                    ____active_22897_alt_22935_stored_22975_prev_22982 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    ___active_22897_alt_22935_prev_22984 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_22897_alt_22935, 0), ))
                    ___active_22897_in_dense_22937_prev_22987 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_22897_nnz_22940_prev_22989 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    ___active_22897_stored_22941_prev_22991 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    ___active_22897_to_sparse_22939_prev_22993 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_22897_use_dense_22938_prev_22995 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_prev_22896_prev_22997 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_22896, 0), ))
                    __active_22897_prev_23000 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_active_22897, 0), ))
                    __push_pull_condition_22973_prev_23003 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_condition_22980_prev_23005 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_cost_22971_prev_23007 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __push_pull_cost_22972_prev_23009 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __push_pull_cost_22978_prev_23011 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __push_pull_cost_22979_prev_23013 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_prev_23015 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_new_prev_23018 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D_new, 0), ))
                    (____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, ) = kernel_0b3b2ba72a6f4a5eb65d4e5da8d9e486(___active_22897_alt_22935_stored_22975, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _D_prev_22896, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, D_new, __G_T_22968_stored_22969, __G_T_22974_stored_22976, _G_T_22968, _G_stored_22970, G, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __active_22897_prev_23000, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_prev_23015, _D_new_prev_23018, finch_size(__active_22897_alt_22935, 0), finch_size(_D_prev_22896, 0), finch_size(_active_22897, 0), finch_size(D, 0), finch_size(D_new, 0))
                    D_new = glam_release!(D_new, glam_args)
                    if __active_22897_in_dense_22937[]
                        __active_22897_in_dense_22937 = glam_release!(__active_22897_in_dense_22937, glam_args)
                        _active_22897 = glam_release!(_active_22897, glam_args)
                        _active_22897 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_22896, 0), ))
                        __active_22897_nnz_22940 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_22897_use_dense_22938 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_22897_to_sparse_22939 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, ) = kernel_4db76fefbb52407f92987761e15ca24d(_D_prev_22896, D, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_prev_23000, __active_22897_stored_22941, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_23015, _G_T_22968, _G_stored_22970, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, G, _active_22897, __active_22897_nnz_22940, __active_22897_use_dense_22938, __active_22897_to_sparse_22939, finch_size(_D_prev_22896, 0), finch_size(_active_22897, 0))
                        if __active_22897_to_sparse_22939[]
                            __active_22897_alt_22935 = glam_release!(__active_22897_alt_22935, glam_args)
                            __active_22897_alt_22935 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_22897, 0), ))
                            (____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, ) = kernel_07e55f36bb2a408595757804f99a5f61(_active_22897, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, __active_22897_alt_22935, finch_size(_active_22897, 0))
                        end
                    else
                        __active_22897_in_dense_22937 = glam_release!(__active_22897_in_dense_22937, glam_args)
                        __active_22897_alt_22935 = glam_release!(__active_22897_alt_22935, glam_args)
                        __active_22897_alt_22935 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_22896, 0), ))
                        (____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_to_sparse_22939, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, ) = kernel_a79f4a2d7b4a4e6fad0e23c2cb6ddf5f(_D_prev_22896, D, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_to_sparse_22939, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, G, __active_22897_alt_22935, finch_size(_D_prev_22896, 0))
                        __active_22897_stored_22941 = glam_dimension_size(__active_22897_alt_22935, 0)
                        __active_22897_use_dense_22938 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, ) = kernel_2149cdf9155c41d5958d9675e22c7c49(__active_22897_stored_22941, __active_22897_alt_22935, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_to_sparse_22939, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, __active_22897_use_dense_22938)
                        if __active_22897_use_dense_22938[]
                            _active_22897 = glam_release!(_active_22897, glam_args)
                            _active_22897 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_22897_alt_22935, 0), ))
                            (____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, ) = kernel_deca0632d1204ce7976d0770ed4bfd0b(__active_22897_alt_22935, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, _active_22897, finch_size(__active_22897_alt_22935, 0))
                        end
                    end
                    __active_22897_in_dense_22937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, ) = kernel_2d136c5137f74b81a77ad8d914440854(__active_22897_use_dense_22938, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, __active_22897_in_dense_22937)
                    if __active_22897_use_dense_22938[]
                        _push_pull_cost_22971 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_22972 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_22973 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, ) = kernel_c6a3c4a08d61440f943a72e47deba93e(_active_22897, D, _D_prev_22896, _G_T_22968, __G_T_22968_stored_22969, G, _G_stored_22970, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_23015, _push_pull_condition_22980, _push_pull_cost_22978, _push_pull_cost_22979, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_condition_22973, finch_size(_active_22897, 0))
                        if _push_pull_condition_22973[]
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_22968, 0), ))
                            _short_circuit_28248 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, D_new, G, ) = kernel_deffa6292e294ce4a4b3774cc7650dde(_active_22897, _G_T_22968, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_stored_22970, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, D_new, _short_circuit_28248, finch_size(_active_22897, 0), finch_size(_G_T_22968, 0))
                            _short_circuit_28248 = glam_release!(_short_circuit_28248, glam_args)
                        else
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            (____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, D_new, G, ) = kernel_be4b8c00a1724cf0b278f64ac97ed1cf(_active_22897, G, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, D_new, finch_size(_active_22897, 0), finch_size(G, 1))
                        end
                    else
                        (____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_cost_22971, _push_pull_cost_22972, D, G, ) = kernel_79e64a05667740d3baeba03a420e60ab(__active_22897_alt_22935, D, _D_prev_22896, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_cost_22971, _push_pull_cost_22972, G, finch_size(__active_22897_alt_22935, 0))
                        ___active_22897_alt_22935_stored_22975 = glam_dimension_size(__active_22897_alt_22935, 0)
                        _push_pull_cost_22978 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_22979 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_22980 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, ) = kernel_b3350dc1848a4f7caf57a8135740ba87(_G_T_22968, ___active_22897_alt_22935_stored_22975, __G_T_22974_stored_22976, G, _G_stored_22970, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _active_22897, _push_pull_condition_22973, _push_pull_cost_22971, _push_pull_cost_22972, D, _push_pull_cost_22978, _push_pull_cost_22979, _push_pull_condition_22980)
                        if _push_pull_condition_22980[]
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_22968, 0), ))
                            _short_circuit_28528 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, D_new, G, ) = kernel_625a9d047451402fa6b1ee6501339402(__active_22897_alt_22935, _G_T_22968, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, G, D_new, _short_circuit_28528, finch_size(__active_22897_alt_22935, 0), finch_size(_G_T_22968, 0))
                            _short_circuit_28528 = glam_release!(_short_circuit_28528, glam_args)
                        else
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            (____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, D_new, G, ) = kernel_5630d717324c4bf59dd04c30b899fe6c(__active_22897_alt_22935, G, ____active_22897_alt_22935_stored_22975_prev_22982, ___active_22897_alt_22935_prev_22984, ___active_22897_alt_22935_stored_22975, ___active_22897_in_dense_22937_prev_22987, ___active_22897_nnz_22940_prev_22989, ___active_22897_stored_22941_prev_22991, ___active_22897_to_sparse_22939_prev_22993, ___active_22897_use_dense_22938_prev_22995, __D_prev_22896_prev_22997, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_prev_23000, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, __push_pull_condition_22973_prev_23003, __push_pull_condition_22980_prev_23005, __push_pull_cost_22971_prev_23007, __push_pull_cost_22972_prev_23009, __push_pull_cost_22978_prev_23011, __push_pull_cost_22979_prev_23013, _D_new_prev_23018, _D_prev_22896, _D_prev_23015, _G_T_22968, _G_stored_22970, _active_22897, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, D_new, finch_size(__active_22897_alt_22935, 0), finch_size(G, 1))
                        end
                    end
                    ____active_22897_alt_22935_stored_22975_changed_22983 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_22897_alt_22935_changed_22986 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_22897_in_dense_22937_changed_22988 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_22897_nnz_22940_changed_22990 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_22897_stored_22941_changed_22992 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_22897_to_sparse_22939_changed_22994 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_22897_use_dense_22938_changed_22996 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_prev_22896_changed_22999 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_22897_changed_23002 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_condition_22973_changed_23004 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_condition_22980_changed_23006 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_cost_22971_changed_23008 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_cost_22972_changed_23010 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_cost_22978_changed_23012 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_cost_22979_changed_23014 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_23017 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_new_changed_23020 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_22981 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___active_22897_alt_22935_stored_22975, __G_T_22968_stored_22969, __G_T_22974_stored_22976, __active_22897_alt_22935, __active_22897_in_dense_22937, __active_22897_nnz_22940, __active_22897_stored_22941, __active_22897_to_sparse_22939, __active_22897_use_dense_22938, _D_prev_22896, _G_T_22968, _G_stored_22970, _active_22897, _changed_22981, _push_pull_condition_22973, _push_pull_condition_22980, _push_pull_cost_22971, _push_pull_cost_22972, _push_pull_cost_22978, _push_pull_cost_22979, D, D_new, G, ) = kernel_f45fa0fffb3f4207929fc215aacb3a0e(D, D_new, ___active_22897_alt_22935_stored_22975, ____active_22897_alt_22935_stored_22975_prev_22982, __active_22897_alt_22935, ___active_22897_alt_22935_prev_22984, __active_22897_in_dense_22937, ___active_22897_in_dense_22937_prev_22987, __active_22897_nnz_22940, ___active_22897_nnz_22940_prev_22989, __active_22897_stored_22941, ___active_22897_stored_22941_prev_22991, __active_22897_to_sparse_22939, ___active_22897_to_sparse_22939_prev_22993, __active_22897_use_dense_22938, ___active_22897_use_dense_22938_prev_22995, _D_prev_22896, __D_prev_22896_prev_22997, _active_22897, __active_22897_prev_23000, _push_pull_condition_22973, __push_pull_condition_22973_prev_23003, _push_pull_condition_22980, __push_pull_condition_22980_prev_23005, _push_pull_cost_22971, __push_pull_cost_22971_prev_23007, _push_pull_cost_22972, __push_pull_cost_22972_prev_23009, _push_pull_cost_22978, __push_pull_cost_22978_prev_23011, _push_pull_cost_22979, __push_pull_cost_22979_prev_23013, _D_prev_23015, _D_new_prev_23018, __G_T_22968_stored_22969, __G_T_22974_stored_22976, _G_T_22968, _G_stored_22970, G, ____active_22897_alt_22935_stored_22975_changed_22983, ___active_22897_alt_22935_changed_22986, ___active_22897_in_dense_22937_changed_22988, ___active_22897_nnz_22940_changed_22990, ___active_22897_stored_22941_changed_22992, ___active_22897_to_sparse_22939_changed_22994, ___active_22897_use_dense_22938_changed_22996, __D_prev_22896_changed_22999, __active_22897_changed_23002, __push_pull_condition_22973_changed_23004, __push_pull_condition_22980_changed_23006, __push_pull_cost_22971_changed_23008, __push_pull_cost_22972_changed_23010, __push_pull_cost_22978_changed_23012, __push_pull_cost_22979_changed_23014, _D_changed_23017, _D_new_changed_23020, _changed_22981, finch_size(D, 0), finch_size(D_new, 0), finch_size(__active_22897_alt_22935, 0), finch_size(_D_prev_22896, 0), finch_size(_active_22897, 0))
                    ____active_22897_alt_22935_stored_22975_changed_22983 = glam_release!(____active_22897_alt_22935_stored_22975_changed_22983, glam_args)
                    ____active_22897_alt_22935_stored_22975_prev_22982 = glam_release!(____active_22897_alt_22935_stored_22975_prev_22982, glam_args)
                    ___active_22897_alt_22935_changed_22986 = glam_release!(___active_22897_alt_22935_changed_22986, glam_args)
                    ___active_22897_alt_22935_prev_22984 = glam_release!(___active_22897_alt_22935_prev_22984, glam_args)
                    ___active_22897_in_dense_22937_changed_22988 = glam_release!(___active_22897_in_dense_22937_changed_22988, glam_args)
                    ___active_22897_in_dense_22937_prev_22987 = glam_release!(___active_22897_in_dense_22937_prev_22987, glam_args)
                    ___active_22897_nnz_22940_changed_22990 = glam_release!(___active_22897_nnz_22940_changed_22990, glam_args)
                    ___active_22897_nnz_22940_prev_22989 = glam_release!(___active_22897_nnz_22940_prev_22989, glam_args)
                    ___active_22897_stored_22941_changed_22992 = glam_release!(___active_22897_stored_22941_changed_22992, glam_args)
                    ___active_22897_stored_22941_prev_22991 = glam_release!(___active_22897_stored_22941_prev_22991, glam_args)
                    ___active_22897_to_sparse_22939_changed_22994 = glam_release!(___active_22897_to_sparse_22939_changed_22994, glam_args)
                    ___active_22897_to_sparse_22939_prev_22993 = glam_release!(___active_22897_to_sparse_22939_prev_22993, glam_args)
                    ___active_22897_use_dense_22938_changed_22996 = glam_release!(___active_22897_use_dense_22938_changed_22996, glam_args)
                    ___active_22897_use_dense_22938_prev_22995 = glam_release!(___active_22897_use_dense_22938_prev_22995, glam_args)
                    __D_prev_22896_changed_22999 = glam_release!(__D_prev_22896_changed_22999, glam_args)
                    __D_prev_22896_prev_22997 = glam_release!(__D_prev_22896_prev_22997, glam_args)
                    __active_22897_changed_23002 = glam_release!(__active_22897_changed_23002, glam_args)
                    __active_22897_prev_23000 = glam_release!(__active_22897_prev_23000, glam_args)
                    __push_pull_condition_22973_changed_23004 = glam_release!(__push_pull_condition_22973_changed_23004, glam_args)
                    __push_pull_condition_22973_prev_23003 = glam_release!(__push_pull_condition_22973_prev_23003, glam_args)
                    __push_pull_condition_22980_changed_23006 = glam_release!(__push_pull_condition_22980_changed_23006, glam_args)
                    __push_pull_condition_22980_prev_23005 = glam_release!(__push_pull_condition_22980_prev_23005, glam_args)
                    __push_pull_cost_22971_changed_23008 = glam_release!(__push_pull_cost_22971_changed_23008, glam_args)
                    __push_pull_cost_22971_prev_23007 = glam_release!(__push_pull_cost_22971_prev_23007, glam_args)
                    __push_pull_cost_22972_changed_23010 = glam_release!(__push_pull_cost_22972_changed_23010, glam_args)
                    __push_pull_cost_22972_prev_23009 = glam_release!(__push_pull_cost_22972_prev_23009, glam_args)
                    __push_pull_cost_22978_changed_23012 = glam_release!(__push_pull_cost_22978_changed_23012, glam_args)
                    __push_pull_cost_22978_prev_23011 = glam_release!(__push_pull_cost_22978_prev_23011, glam_args)
                    __push_pull_cost_22979_changed_23014 = glam_release!(__push_pull_cost_22979_changed_23014, glam_args)
                    __push_pull_cost_22979_prev_23013 = glam_release!(__push_pull_cost_22979_prev_23013, glam_args)
                    _D_changed_23017 = glam_release!(_D_changed_23017, glam_args)
                    _D_new_changed_23020 = glam_release!(_D_new_changed_23020, glam_args)
                    _D_new_prev_23018 = glam_release!(_D_new_prev_23018, glam_args)
                    _D_prev_23015 = glam_release!(_D_prev_23015, glam_args)
                end
                _changed_22981 = glam_release!(_changed_22981, glam_args)
                break
            end
            _changed_23021 = glam_release!(_changed_23021, glam_args)
            __active_22897_in_alt_22942 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_22897_in_alt_22942, D, ) = kernel_6fb38a019e624b3fb6519d148a429eea(__active_22897_in_dense_22937, D, __active_22897_in_alt_22942)
            __active_22897_alt_22935 = glam_release!(__active_22897_alt_22935, glam_args)
            __active_22897_in_dense_22937 = glam_release!(__active_22897_in_dense_22937, glam_args)
            _D_prev_22896 = glam_release!(_D_prev_22896, glam_args)
            _active_22897 = glam_release!(_active_22897, glam_args)
            D_new = glam_release!(D_new, glam_args)
            if __active_22897_in_alt_22942[]
                __active_22897_in_alt_22942 = glam_release!(__active_22897_in_alt_22942, glam_args)
            else
                __active_22897_in_alt_22942 = glam_release!(__active_22897_in_alt_22942, glam_args)
            end
            break
        end
        _changed_23055 = glam_release!(_changed_23055, glam_args)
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
