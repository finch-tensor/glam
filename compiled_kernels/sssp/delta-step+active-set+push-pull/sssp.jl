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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#20904 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#20904, G, source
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#20940 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#20941 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#20941, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_7823c55e2cd245db992e75ce906a563a(v0,v1,v2,v3,v4,v6,v7)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v3 .= true
        for v8 = 1:v6
            for v9 = 1:v7
                v3[] &= (0 <= v2[v9,v8])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v3[]
        return v4,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#20910 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#20906, #init_arg#20910, #start#20907, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
    Finch.@finch_kernel function kernel_d6263dc5dd14414fb3414b18480b5d4e(v0,v1,v2,v3,v4,v5)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#20918 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#20939 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#20908, #condition#20939, #delta#20906, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_efcb77c51aae441ba2109700814b620f(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#20920 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20927 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#20948 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#20919, #condition#20927, #delta#20906, #init_arg#20948, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_1027c8ea4e8042879d87f074c622bf03(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#20921 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20926 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, #D_bucket#20908, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #condition#20926, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_295c973e45064cd9aeb51ea0466af68f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v23)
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
# arguments: #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#20996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20998 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, #D_bucket#20908, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #push_pull_condition#20998, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_806f4e7bcb734fbb9337bbac74a5907e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20924 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#21290 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, #D_bucket_prev#20909, #D_reached#20924, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_bb25ad3935964611929bf8168dfa1bdd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20924 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, #D_bucket_prev#20909, #D_reached#20924, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_7b7c11d77703428da6f45690ad971168(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20924 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#20921 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#20954 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, #D_bucket#20908, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #condition#20926, #delta#20906, #hi#20923, #init_arg#20954, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_158eba1e821b4792a8e215abaf354a30(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v28)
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
# arguments: ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20926 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_dense#20955, #D_bucket#20908, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #condition#20926, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_b09321ca3ff4471bbab16ff766cd97a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 11
# arguments: #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#21002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#21003 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#21004 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_dense#20955, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #push_pull_condition#21004, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_a882492f34dc426d8e74ea04203d53d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v29)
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
# arguments: #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20924 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#21572 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_dense#20955, #D_bucket_prev#20909, #D_reached#20924, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_8c0a0c33926647889f5b7e66b750c7e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20924 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_dense#20955, #D_bucket_prev#20909, #D_reached#20924, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_5305ff3595a548a491c8d9ebce45ad9d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20924 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#20921 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20926 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_dense#20955, #D_bucket#20908, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #condition#20926, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_bb0551552e154bc89eec24fbb2c48500(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v30)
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
# arguments: #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20942_nnz#20958 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20942_use_dense#20956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20942_to_sparse#20957 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_to_sparse#20957, ##active#20942_use_dense#20956, #D_bucket#20908, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_b6e8284b3a0f4819bf85313528c3acb2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v28)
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
# arguments: #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_use_dense#20956 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_use_dense#20956, #D_bucket#20908, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_3bf645dd3e4448d7973296d3f83cdbc8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, #D_bucket#20908, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_d4c55ca0e16e4da2952cdbc2f2f44868(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: ##active#20942_stored#20959 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20942_use_dense#20956 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_use_dense#20956, #D_bucket#20908, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_708934aa2ebc4ddeb1409513cdd5f8e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v1,v18,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 19
# arguments: ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_use_dense#20956 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_use_dense#20956, #D_bucket#20908, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_812846f1714b4fefb3a51027ede54cab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= Inf
        for v27 = 1:v18
            v17[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        return v1,v2,v3,v4,v0,v5,v6,v7,v8,v9,v17,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 20
# arguments: ##active#20942_use_dense#20956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_dense#20955, ##active#20942_use_dense#20956, #D_bucket#20908, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_61da4ed136c14f88a1bab6832c2c3d0a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v18,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 21
# arguments: #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#21008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#21009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#21010 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_dense#20955, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #push_pull_condition#21010, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_8074e81b633248e2ae28d13110441cf8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20924 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#22158 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_dense#20955, #D_bucket_prev#20909, #D_reached#20924, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
# reuses kernel_8c0a0c33926647889f5b7e66b750c7e3

# block kernel 23
# arguments: #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20924 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_dense#20955, #D_bucket_prev#20909, #D_reached#20924, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
# reuses kernel_5305ff3595a548a491c8d9ebce45ad9d

# block kernel 24
# arguments: ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_dense#20955, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_9e712b9bdfdf4eaba92b5b711f7426b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v27 = 1:v18
            if !isequal(v0[v27],Inf)
                v2[v27] := v1[v27]
            end
        end
        return v3,v4,v5,v6,v0,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 25
# arguments: #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#20942_alt#20953_stored#21012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#21015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#21016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#21017 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_dense#20955, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #push_pull_condition#21017, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_47cc9c4fca9e4dad848cb5d020927fe9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20924 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#22305 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_dense#20955, #D_bucket_prev#20909, #D_reached#20924, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_9636dfd6d4164db9a631b231f6db9f0c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20924 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_dense#20955, #D_bucket_prev#20909, #D_reached#20924, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_c62f147fda5c40c39935ac3d14eb7629(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20924 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#20922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#20921 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20926 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_dense#20955, #D_bucket#20908, #D_bucket_prev#20909, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #condition#20926, #delta#20906, #hi#20923, #lo#20922, #start#20907, D, G
# reuses kernel_bb0551552e154bc89eec24fbb2c48500

# block kernel 29
# arguments: ##active#20942_in_dense#20955 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20942_in_alt#20960 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, ##active#20942_alt#20953, ##active#20942_in_alt#20960, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_91c12e78049f446db19b6d7c00b46810(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 30
# arguments: ##active#20942_alt#20953 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #delta#20906, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_146088ef767a4bc19f19ac10862ee836(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v20 = 1:v13
            v12[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        return v1,v2,v3,v4,v5,v6,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 31
# arguments: #bucket#20919 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20993_stored#20994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20999_stored#21000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21005_stored#21006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21011_stored#21013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20942 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#20920 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20927 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20993_stored#20994, ##G_T#20999_stored#21000, ##G_T#21005_stored#21006, ##G_T#21011_stored#21013, #G_T#20993, #G_stored#20995, #active#20942, #bucket#20919, #condition#20927, #delta#20906, #start#20907, D, G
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
    Finch.@finch_kernel function kernel_5d3bb902bd944eccab21a9ae5d0c022b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#20929 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20938 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#20915, #G_L#20912, #bucket#20928, #condition#20938, #delta#20906, #start#20907, D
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
    Finch.@finch_kernel function kernel_deea2accf15e4c16a50fe399c09397e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#20930 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#20908, #G_H#20915, #G_L#20912, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_c8fcb179d3814935985f7bb2a9e11a24(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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
# arguments: #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#20950 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #bucket#20928, #delta#20906, #hi#20932, #init_arg#20950, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_3ec6864cd9d64dc7a78857855fb05979(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#20930 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#20962 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #init_arg#20962, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_b28a9607e8f94a86b47f1a4adc6d1ea0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v23)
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
# arguments: ##active#20943_alt#20961 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20963 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20943_alt#20961, ##active#20943_in_dense#20963, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_25bcfca4be514d159755506443d21ab5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 37
# arguments: #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20943_alt#20961 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20963 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#20930 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20943_alt#20961, ##active#20943_in_dense#20963, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_8e231d2a4c1a43a2a8e5e627de1f7a9d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v24,v25)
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
# arguments: #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20961 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_nnz#20966 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20943_use_dense#20964 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20943_to_sparse#20965 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20943_alt#20961, ##active#20943_to_sparse#20965, ##active#20943_use_dense#20964, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_3fb6dd16bebb4fd59952e988929ae776(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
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
# arguments: #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_use_dense#20964 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20961 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#20943_alt#20961, ##active#20943_use_dense#20964, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_e050fb9f603840ce975eeb9e918949d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20961 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#20943_alt#20961, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_99ee0f895310466aab74d2df2d7e8b82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: ##active#20943_stored#20967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20943_alt#20961 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_use_dense#20964 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20943_alt#20961, ##active#20943_use_dense#20964, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_1bfd73910dae43d2b607424242b975a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 42
# arguments: ##active#20943_alt#20961 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20943_use_dense#20964 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#20943_alt#20961, ##active#20943_use_dense#20964, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_9fef2552f5f343fda948e7e40ed78b14(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v0,v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 43
# arguments: ##active#20943_use_dense#20964 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20943_alt#20961 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20963 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20943_alt#20961, ##active#20943_in_dense#20963, ##active#20943_use_dense#20964, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_2aba565ef2a54471a5a34f4ba76fd965(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 44
# arguments: #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20943_alt#20961 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20963 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#20943_alt#20961, ##active#20943_in_dense#20963, #D_bucket_prev#20909, #D_reached#20933, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_456b4e6d55744817b2cd2dded0c5ca21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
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
# arguments: ##active#20943_alt#20961 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20943_in_dense#20963 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#20943_alt#20961, ##active#20943_in_dense#20963, #D_bucket_prev#20909, #D_reached#20933, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_ef02b84b5c2a4b97be3503cece240225(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20961 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20963 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#20930 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20943_alt#20961, ##active#20943_in_dense#20963, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_cbaaf42a0448428a8d875a6f193c8d58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v25)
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
# arguments: ##active#20943_in_dense#20963 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_alt#20968 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20943_in_alt#20968, #G_H#20915, #G_L#20912, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_135778392eae4e969b9df3b5e8e5365f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 48
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#20951 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#20908_prev#20944, #D_bucket#20908, #G_H#20915, #G_L#20912, #bucket#20928, #delta#20906, #init_arg#20951, #start#20907, D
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
    Finch.@finch_kernel function kernel_7bfcf9e61c9f4993a47f9c35a0da1248(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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
# arguments: #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#20935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#20929 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20938 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#20949 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#20908_prev#20944, #G_H#20915, #G_L#20912, #active#20945, #bucket#20928, #condition#20938, #delta#20906, #init_arg#20949, #start#20907, D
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
    Finch.@finch_kernel function kernel_8ba0208820b44deba70ea1037f3bd48a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v21)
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
# arguments: #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20938 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#20978 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#20908_prev#20944, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #condition#20938, #delta#20906, #init_arg#20978, #start#20907, D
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
    Finch.@finch_kernel function kernel_07adea94545b41e886e5a52cc0797aae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 51
# arguments: ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20938 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #condition#20938, #delta#20906, #start#20907, D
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
    Finch.@finch_kernel function kernel_0ae0d7ab0bc0458594c37c3691b4cfdd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 52
# arguments: #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#20930 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_2953f68429bf4156a0974cb70dbe2099(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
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
# arguments: #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#20930 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#20970 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #init_arg#20970, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_8aabfeab037041fda9a4f40bede80074(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v21,v27,v28)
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
# arguments: ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20971 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_in_dense#20971, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_413be11b07e54844909e38548e15380a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 55
# arguments: #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20971 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#20930 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_in_dense#20971, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_bbe22a87e5584894bee0c2c5c95fa217(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v29,v30)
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
# arguments: #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_nnz#20974 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20943_use_dense#20972 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20943_to_sparse#20973 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_to_sparse#20973, ##active#20943_use_dense#20972, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_0f0cd01b99d641aab2c3f42b18da410e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v28)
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
# arguments: #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_use_dense#20972 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_use_dense#20972, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_0b4ab0311fb94b02a4eb7d14e7591aa7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_21c6a999f30c45759b6d5feeed7cb783(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: ##active#20943_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_use_dense#20972 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_use_dense#20972, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_4cb42f6abcfe4262bddfe539345598c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 60
# arguments: ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_use_dense#20972 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_use_dense#20972, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_daaf3a7564e34c38a9d3e1d75a9bbdb3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v27 = 1:v16
            v15[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 61
# arguments: ##active#20943_use_dense#20972 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20971 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_in_dense#20971, ##active#20943_use_dense#20972, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_8dd5aa9c81b74feda8c63a4a8b3eca4c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 62
# arguments: #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20971 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_in_dense#20971, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket_prev#20909, #D_reached#20933, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_244b32e0fa954dc2ac0361c20ff9baf9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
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
# arguments: ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20971 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_in_dense#20971, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket_prev#20909, #D_reached#20933, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_ffe1d0ebce254a4cabe5b41e2b526768(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20971 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#20930 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_in_dense#20971, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_519f0500c5394b0fa88509ba8245ebf8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v30)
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
# arguments: ##active#20943_in_dense#20971 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_alt#20976 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_in_alt#20976, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_8e66100e776c46df8c882781fad499fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 66
# arguments: ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #G_H#20915, #G_L#20912, #active#20943, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_6e8986ea881248f7be4529c5613ef2fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 67
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#20935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#20929 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20938 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #condition#20938, #delta#20906, #start#20907, D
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
    Finch.@finch_kernel function kernel_1788cdd59fc840048caf0bea3ad23417(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v26,v27)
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
# arguments: #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#20930 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_b3bfcd4a299d4a51bf1b5f196527d387(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25)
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
# arguments: #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#20930 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#20970 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #init_arg#20970, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_81a030b0a89d49798b4794990609d7dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v22,v29,v30)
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
# arguments: ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20971 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_in_dense#20971, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_47796b54e4704c9cab94b8d21cf5a4c5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= true
        return v0,v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 71
# arguments: #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20971 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#20930 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_in_dense#20971, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_01d6a0502ff04927801f898fd09fae72(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v24,v31,v32)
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
# arguments: #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_nnz#20974 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20943_use_dense#20972 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20943_to_sparse#20973 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_to_sparse#20973, ##active#20943_use_dense#20972, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_ba297c4722d7433e9db8bf1706fdb158(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30)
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
# arguments: #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_use_dense#20972 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_use_dense#20972, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_a1063e6e54df48638235cc99efbd81d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_574b9f98690d476c9c62f07a0090d118(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##active#20943_stored#20975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_use_dense#20972 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_use_dense#20972, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_2370430d7b2e4e71b6e945492b81481a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 76
# arguments: ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_use_dense#20972 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_use_dense#20972, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_411970e372664b72af95127db588d340(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v29 = 1:v17
            v16[v29] <<Finch.initwrite(Inf)>>= v0[v29]
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 77
# arguments: ##active#20943_use_dense#20972 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20971 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_in_dense#20971, ##active#20943_use_dense#20972, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_87d1514c8c964eb08b87d68f031082c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 78
# arguments: #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20971 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_in_dense#20971, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket_prev#20909, #D_reached#20933, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_6ff7b6fe071341cbbafdd4d7aec70855(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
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
# arguments: ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20971 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_in_dense#20971, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket_prev#20909, #D_reached#20933, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_3563efe95e2f4d28b5940575fd5cd113(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20933 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#20909 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_dense#20971 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#20930 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20937 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_in_dense#20971, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #D_bucket_prev#20909, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #condition#20937, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_d39b910033d64177ae8588131729b10b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v32)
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
# arguments: ##active#20943_in_dense#20971 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20943_in_alt#20976 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20943_alt#20969, ##active#20943_in_alt#20976, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_14812b2e6ee94573af4006c1245c937f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 82
# arguments: ##active#20943_alt#20969 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #hi#20932, #lo#20931, #start#20907, D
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
    Finch.@finch_kernel function kernel_f80c857caa8d49ae89464edf367bba02(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(Inf)>>= v0[v24]
        end
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 83
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#20931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20932 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_bucket#20908, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #start#20907, D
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
    Finch.@finch_kernel function kernel_53a9ced84f184cc2b888640d813c94a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v24] >= v1[]),(v0[v24] < v2[])),v0[v24],Inf)
        end
        return v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v0
    end
end)

# block kernel 84
# arguments: ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_nnz#20982 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20945_use_dense#20980 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20945_to_sparse#20981 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_to_sparse#20981, ##active#20945_use_dense#20980, #D_bucket#20908, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #start#20907, D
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
    Finch.@finch_kernel function kernel_b1d265c92fb2471a83fb44984637ef4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v23)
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
# arguments: #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_use_dense#20980 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_use_dense#20980, #D_bucket#20908, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #start#20907, D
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
    Finch.@finch_kernel function kernel_8557ac9ac75d4f6da08ed351226603cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, #D_bucket#20908, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #start#20907, D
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
    Finch.@finch_kernel function kernel_1ba4832bceed43b699e165905456ebf6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: ##active#20945_stored#20983 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_use_dense#20980 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_use_dense#20980, #D_bucket#20908, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #start#20907, D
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
    Finch.@finch_kernel function kernel_dbdc4ba18e7e4a599c6887ecb31c33b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 88
# arguments: ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_use_dense#20980 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_use_dense#20980, #D_bucket#20908, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #start#20907, D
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
    Finch.@finch_kernel function kernel_f6a45184e89f4f1c8bbcfc0a3d9c669f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v22 = 1:v12
            v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v0,v2,v3,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 89
# arguments: ##active#20945_use_dense#20980 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_in_dense#20979, ##active#20945_use_dense#20980, #D_bucket#20908, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #start#20907, D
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
    Finch.@finch_kernel function kernel_5bb2279beb7a4b7fa2df5fcca18c27a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 90
# arguments: #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#20935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_reached_heavy#20935, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #start#20907, D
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
    Finch.@finch_kernel function kernel_d85137f04d9e4be588d0b47f26f094b7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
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
# arguments: ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#20908 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#20935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #D_reached_heavy#20935, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #delta#20906, #start#20907, D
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
    Finch.@finch_kernel function kernel_ca78cc7d25294f8b851bda24f57346f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#20935 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#20928 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#20907 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#20906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#20908_prev#20944 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_alt#20977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20915 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20912 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20943 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20945 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#20929 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20938 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#20908_prev#20944, ##active#20945_alt#20977, ##active#20945_in_dense#20979, #G_H#20915, #G_L#20912, #active#20943, #active#20945, #bucket#20928, #condition#20938, #delta#20906, #start#20907, D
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
    Finch.@finch_kernel function kernel_24bdcdb4f1964d77a8950396a205c5b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: ##active#20945_in_dense#20979 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20945_in_alt#20984 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20945_in_alt#20984, D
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

# block kernel 94
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#21045 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#21045, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d3e07ac4b0ec4999ba59806f9a3623f9(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 95
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#20952 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#20946, #init_arg#20952, D, G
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

# block kernel 96
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#20986 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#20946, #init_arg#20986, D, G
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

# block kernel 97
# arguments: ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20947_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#21038 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20947_alt#20985, ##active#20947_in_dense#20987, #D_prev#20946, #changed#21038, D, G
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

# block kernel 98
# arguments: #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20947_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#20947_alt#20985, ##active#20947_in_dense#20987, #D_prev#20946, #active#20947, D, G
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

# block kernel 99
# arguments: ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20947_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#21031 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_in_dense#20987, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, #changed#21031, D, G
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

# block kernel 100
# arguments: #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20947_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#20946_prev#21032, ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_in_dense#20987, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, D, G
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

# block kernel 101
# arguments: #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20947_nnz#20990 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20947_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20947_to_sparse#20989 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#20946_prev#21032, ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_to_sparse#20989, ##active#20947_use_dense#20988, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, D, G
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

# block kernel 102
# arguments: #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#20946_prev#21032, ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_use_dense#20988, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, D, G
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

# block kernel 103
# arguments: #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#20946_prev#21032, ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, D, G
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

# block kernel 104
# arguments: ##active#20947_stored#20991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20947_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#20946_prev#21032, ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_use_dense#20988, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, D, G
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

# block kernel 105
# arguments: ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#20946_prev#21032, ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_use_dense#20988, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, D, G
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

# block kernel 106
# arguments: ##active#20947_use_dense#20988 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20947_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#20946_prev#21032, ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_in_dense#20987, ##active#20947_use_dense#20988, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, D, G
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

# block kernel 107
# arguments: #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20947_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#21021 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#21022 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#21023 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#20946_prev#21032, ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_in_dense#20987, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, #push_pull_condition#21023, D, G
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

# block kernel 108
# arguments: #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20947_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#25440 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#20946_prev#21032, ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_in_dense#20987, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, D, D_new, G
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

# block kernel 109
# arguments: #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20947_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#20946_prev#21032, ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_in_dense#20987, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, D, D_new, G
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

# block kernel 110
# arguments: ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#20946_prev#21032, ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_in_dense#20987, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, D, G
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

# block kernel 111
# arguments: #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#20947_alt#20985_stored#21025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20947_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#21028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#21029 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#21030 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#20946_prev#21032, ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_in_dense#20987, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, #push_pull_condition#21030, D, G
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

# block kernel 112
# arguments: ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#25554 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#20946_prev#21032, ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_in_dense#20987, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, D, D_new, G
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

# block kernel 113
# arguments: ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#20946_prev#21032, ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_in_dense#20987, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, D, D_new, G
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

# block kernel 114
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20946 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#20946_prev#21032 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#21018_stored#21019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21024_stored#21026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20947_alt#20985 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20947_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21018 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#21020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20947 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#20946_changed#21034 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#21037 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#21031 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21018_stored#21019, ##G_T#21024_stored#21026, ##active#20947_alt#20985, ##active#20947_in_dense#20987, #D_prev#20946, #G_T#21018, #G_stored#21020, #active#20947, #changed#21031, D, G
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

# block kernel 115
# arguments: ##active#20947_in_dense#20987 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20947_in_alt#20992 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20947_in_alt#20992, D
# reuses kernel_e2204e7a2ef14c6e9dcf54376976d3f8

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
    local _init_arg_20904, D, _ok_20940, _condition_20941, _delta_20906, _start_20907, _init_arg_20910, _D_bucket_20908, _ok_20918, _condition_20939, _bucket_20919, _remaining_20920, _condition_20927, _init_arg_20948, _active_20942, _G_T_20993, _G_stored_20995, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _lo_20922, _hi_20923, _count_20921, _condition_20926, _D_bucket_prev_20909, _push_pull_cost_20996, _push_pull_cost_20997, _push_pull_condition_20998, _D_reached_20924, _short_circuit_21290, _init_arg_20954, __active_20942_alt_20953, __active_20942_in_dense_20955, _push_pull_cost_21002, _push_pull_cost_21003, _push_pull_condition_21004, _short_circuit_21572, __active_20942_nnz_20958, __active_20942_use_dense_20956, __active_20942_to_sparse_20957, __active_20942_stored_20959, _push_pull_cost_21008, _push_pull_cost_21009, _push_pull_condition_21010, _short_circuit_22158, ___active_20942_alt_20953_stored_21012, _push_pull_cost_21015, _push_pull_cost_21016, _push_pull_condition_21017, _short_circuit_22305, __active_20942_in_alt_20960, _G_L_20912, _G_H_20915, _bucket_20928, _remaining_20929, _condition_20938, _lo_20931, _hi_20932, _count_20930, _condition_20937, _init_arg_20950, _active_20943, _D_reached_20933, _init_arg_20962, __active_20943_alt_20961, __active_20943_in_dense_20963, __active_20943_nnz_20966, __active_20943_use_dense_20964, __active_20943_to_sparse_20965, __active_20943_stored_20967, __active_20943_in_alt_20968, __D_bucket_20908_prev_20944, _init_arg_20951, _active_20945, _D_reached_heavy_20935, _init_arg_20949, _init_arg_20978, __active_20945_alt_20977, __active_20945_in_dense_20979, _init_arg_20970, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20943_nnz_20974, __active_20943_use_dense_20972, __active_20943_to_sparse_20973, __active_20943_stored_20975, __active_20943_in_alt_20976, __active_20945_nnz_20982, __active_20945_use_dense_20980, __active_20945_to_sparse_20981, __active_20945_stored_20983, __active_20945_in_alt_20984, _changed_21045, _D_prev_20946, _init_arg_20952, _active_20947, D_new, _init_arg_20986, __active_20947_alt_20985, __active_20947_in_dense_20987, _changed_21038, _G_T_21018, _G_stored_21020, __G_T_21018_stored_21019, __G_T_21024_stored_21026, _changed_21031, __D_prev_20946_prev_21032, __active_20947_nnz_20990, __active_20947_use_dense_20988, __active_20947_to_sparse_20989, __active_20947_stored_20991, _push_pull_cost_21021, _push_pull_cost_21022, _push_pull_condition_21023, _short_circuit_25440, ___active_20947_alt_20985_stored_21025, _push_pull_cost_21028, _push_pull_cost_21029, _push_pull_condition_21030, _short_circuit_25554, __D_prev_20946_changed_21034, _D_changed_21037, __active_20947_in_alt_20992
    glam_args = (G, source, )
    _init_arg_20904 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_20904, G, source, ) = kernel_f712bec0009e4f94b21c5aa714e3641d(G, source, _init_arg_20904)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20904[]))), Int(_init_arg_20904[])))
    _init_arg_20904 = glam_release!(_init_arg_20904, glam_args)
    _ok_20940 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_20941 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_20941, D, G, ) = kernel_7823c55e2cd245db992e75ce906a563a(D, source, G, _ok_20940, _condition_20941, finch_size(G, 0), finch_size(G, 1))
    _ok_20940 = glam_release!(_ok_20940, glam_args)
    if _condition_20941[]
        _condition_20941 = glam_release!(_condition_20941, glam_args)
        _delta_20906 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_20907 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_20910 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_20906, _init_arg_20910, _start_20907, D, G, ) = kernel_d6263dc5dd14414fb3414b18480b5d4e(D, G, _delta_20906, _start_20907, _init_arg_20910, finch_size(D, 0))
        _D_bucket_20908 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20910[]))), Int(_init_arg_20910[])))
        _init_arg_20910 = glam_release!(_init_arg_20910, glam_args)
        _ok_20918 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_20939 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_20908, _condition_20939, _delta_20906, _start_20907, D, G, ) = kernel_efcb77c51aae441ba2109700814b620f(G, _delta_20906, _D_bucket_20908, _start_20907, D, _ok_20918, _condition_20939, finch_size(G, 0), finch_size(G, 1))
        _ok_20918 = glam_release!(_ok_20918, glam_args)
        if _condition_20939[]
            _condition_20939 = glam_release!(_condition_20939, glam_args)
            _bucket_20919 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_20920 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_20927 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_20948 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_bucket_20919, _condition_20927, _delta_20906, _init_arg_20948, _start_20907, D, G, ) = kernel_1027c8ea4e8042879d87f074c622bf03(_D_bucket_20908, _delta_20906, _start_20907, D, G, _bucket_20919, _remaining_20920, _condition_20927, _init_arg_20948)
            _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
            _remaining_20920 = glam_release!(_remaining_20920, glam_args)
            _active_20942 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20948[]))), Int(_init_arg_20948[])))
            _init_arg_20948 = glam_release!(_init_arg_20948, glam_args)
            _G_T_20993 = glam_transpose(G, (1, 0,))
            _G_stored_20995 = glam_dimension_size(G, 1)
            __G_T_20993_stored_20994 = glam_dimension_size(_G_T_20993, 1)
            __G_T_20999_stored_21000 = glam_dimension_size(_G_T_20993, 1)
            __G_T_21005_stored_21006 = glam_dimension_size(_G_T_20993, 1)
            __G_T_21011_stored_21013 = glam_dimension_size(_G_T_20993, 1)
            while _condition_20927[]
                _condition_20927 = glam_release!(_condition_20927, glam_args)
                _lo_20922 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_20923 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_20908 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_20921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_20926 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _D_bucket_20908, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _condition_20926, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_295c973e45064cd9aeb51ea0466af68f(_start_20907, _bucket_20919, _delta_20906, D, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _G_T_20993, _G_stored_20995, _active_20942, G, _lo_20922, _hi_20923, _D_bucket_20908, _count_20921, _condition_20926, finch_size(D, 0), finch_size(_D_bucket_20908, 0))
                _count_20921 = glam_release!(_count_20921, glam_args)
                while _condition_20926[]
                    _condition_20926 = glam_release!(_condition_20926, glam_args)
                    _D_bucket_prev_20909 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_20908, 0), ))
                    _push_pull_cost_20996 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_20997 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_20998 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _push_pull_condition_20998, _start_20907, D, G, ) = kernel_806f4e7bcb734fbb9337bbac74a5907e(_D_bucket_20908, _G_T_20993, __G_T_20993_stored_20994, G, _G_stored_20995, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, _D_bucket_prev_20909, _push_pull_cost_20996, _push_pull_cost_20997, _push_pull_condition_20998, finch_size(_D_bucket_20908, 0))
                    _push_pull_cost_20996 = glam_release!(_push_pull_cost_20996, glam_args)
                    _push_pull_cost_20997 = glam_release!(_push_pull_cost_20997, glam_args)
                    if _push_pull_condition_20998[]
                        _push_pull_condition_20998 = glam_release!(_push_pull_condition_20998, glam_args)
                        _D_reached_20924 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_20993, 0), ))
                        _short_circuit_21290 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _D_bucket_prev_20909, _D_reached_20924, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_bb25ad3935964611929bf8168dfa1bdd(_D_bucket_20908, _G_T_20993, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _D_bucket_prev_20909, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, _D_reached_20924, _short_circuit_21290, finch_size(_D_bucket_20908, 0), finch_size(_G_T_20993, 0))
                        _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                        _short_circuit_21290 = glam_release!(_short_circuit_21290, glam_args)
                    else
                        _push_pull_condition_20998 = glam_release!(_push_pull_condition_20998, glam_args)
                        _D_reached_20924 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                        (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _D_bucket_prev_20909, _D_reached_20924, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_7b7c11d77703428da6f45690ad971168(_D_bucket_20908, G, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, _D_reached_20924, finch_size(_D_bucket_20908, 0), finch_size(G, 1))
                        _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                    end
                    _D_bucket_20908 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_20921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_20926 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_20954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _condition_20926, _delta_20906, _hi_20923, _init_arg_20954, _lo_20922, _start_20907, D, G, ) = kernel_158eba1e821b4792a8e215abaf354a30(D, _D_reached_20924, _lo_20922, _hi_20923, _D_bucket_prev_20909, _active_20942, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _G_T_20993, _G_stored_20995, _bucket_20919, _delta_20906, _start_20907, G, _D_bucket_20908, _count_20921, _condition_20926, _init_arg_20954, finch_size(D, 0), finch_size(_D_reached_20924, 0), finch_size(_D_bucket_20908, 0))
                    _D_reached_20924 = glam_release!(_D_reached_20924, glam_args)
                    _count_20921 = glam_release!(_count_20921, glam_args)
                    __active_20942_alt_20953 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20954[]))), Int(_init_arg_20954[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_20954[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_20954 = glam_release!(_init_arg_20954, glam_args)
                    __active_20942_in_dense_20955 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _condition_20926, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_b09321ca3ff4471bbab16ff766cd97a4(__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _condition_20926, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, __active_20942_in_dense_20955)
                    while _condition_20926[]
                        _condition_20926 = glam_release!(_condition_20926, glam_args)
                        _active_20942 = glam_release!(_active_20942, glam_args)
                        _active_20942 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_20909, 0), ))
                        _push_pull_cost_21002 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_21003 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_21004 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _push_pull_condition_21004, _start_20907, D, G, ) = kernel_a882492f34dc426d8e74ea04203d53d4(_D_bucket_prev_20909, _D_bucket_20908, _G_T_20993, __G_T_20999_stored_21000, G, _G_stored_20995, __G_T_20993_stored_20994, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, _active_20942, _push_pull_cost_21002, _push_pull_cost_21003, _push_pull_condition_21004, finch_size(_D_bucket_prev_20909, 0), finch_size(_active_20942, 0))
                        _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                        _push_pull_cost_21002 = glam_release!(_push_pull_cost_21002, glam_args)
                        _push_pull_cost_21003 = glam_release!(_push_pull_cost_21003, glam_args)
                        if _push_pull_condition_21004[]
                            _push_pull_condition_21004 = glam_release!(_push_pull_condition_21004, glam_args)
                            _D_reached_20924 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_20993, 0), ))
                            _short_circuit_21572 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _D_reached_20924, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_8c0a0c33926647889f5b7e66b750c7e3(_active_20942, _G_T_20993, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _G_stored_20995, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, _D_reached_20924, _short_circuit_21572, finch_size(_active_20942, 0), finch_size(_G_T_20993, 0))
                            _short_circuit_21572 = glam_release!(_short_circuit_21572, glam_args)
                        else
                            _push_pull_condition_21004 = glam_release!(_push_pull_condition_21004, glam_args)
                            _D_reached_20924 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _D_reached_20924, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_5305ff3595a548a491c8d9ebce45ad9d(_active_20942, G, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, _D_reached_20924, finch_size(_active_20942, 0), finch_size(G, 1))
                        end
                        _D_bucket_20908 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _count_20921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_20926 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _condition_20926, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_bb0551552e154bc89eec24fbb2c48500(D, _D_reached_20924, _lo_20922, _hi_20923, _D_bucket_prev_20909, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _start_20907, G, _D_bucket_20908, _count_20921, _condition_20926, finch_size(D, 0), finch_size(_D_reached_20924, 0), finch_size(_D_bucket_20908, 0))
                        _D_reached_20924 = glam_release!(_D_reached_20924, glam_args)
                        _count_20921 = glam_release!(_count_20921, glam_args)
                        while _condition_20926[]
                            _condition_20926 = glam_release!(_condition_20926, glam_args)
                            if __active_20942_in_dense_20955[]
                                __active_20942_in_dense_20955 = glam_release!(__active_20942_in_dense_20955, glam_args)
                                _active_20942 = glam_release!(_active_20942, glam_args)
                                _active_20942 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_20909, 0), ))
                                __active_20942_nnz_20958 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                __active_20942_use_dense_20956 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_20942_to_sparse_20957 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_to_sparse_20957, __active_20942_use_dense_20956, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_b6e8284b3a0f4819bf85313528c3acb2(_D_bucket_prev_20909, _D_bucket_20908, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, _G_T_20993, _G_stored_20995, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, _active_20942, __active_20942_nnz_20958, __active_20942_use_dense_20956, __active_20942_to_sparse_20957, finch_size(_D_bucket_prev_20909, 0), finch_size(_active_20942, 0))
                                __active_20942_nnz_20958 = glam_release!(__active_20942_nnz_20958, glam_args)
                                if __active_20942_to_sparse_20957[]
                                    __active_20942_to_sparse_20957 = glam_release!(__active_20942_to_sparse_20957, glam_args)
                                    __active_20942_alt_20953 = glam_release!(__active_20942_alt_20953, glam_args)
                                    __active_20942_alt_20953 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20942, 0), ))
                                    (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_use_dense_20956, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_3bf645dd3e4448d7973296d3f83cdbc8(_active_20942, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_use_dense_20956, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, __active_20942_alt_20953, finch_size(_active_20942, 0))
                                else
                                    __active_20942_to_sparse_20957 = glam_release!(__active_20942_to_sparse_20957, glam_args)
                                end
                            else
                                __active_20942_in_dense_20955 = glam_release!(__active_20942_in_dense_20955, glam_args)
                                __active_20942_alt_20953 = glam_release!(__active_20942_alt_20953, glam_args)
                                __active_20942_alt_20953 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_20909, 0), ))
                                (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_d4c55ca0e16e4da2952cdbc2f2f44868(_D_bucket_prev_20909, _D_bucket_20908, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, __active_20942_alt_20953, finch_size(_D_bucket_prev_20909, 0))
                                __active_20942_stored_20959 = glam_dimension_size(__active_20942_alt_20953, 0)
                                __active_20942_use_dense_20956 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_use_dense_20956, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_708934aa2ebc4ddeb1409513cdd5f8e2(__active_20942_stored_20959, __active_20942_alt_20953, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, __active_20942_use_dense_20956)
                                __active_20942_stored_20959 = glam_release!(__active_20942_stored_20959, glam_args)
                                if __active_20942_use_dense_20956[]
                                    _active_20942 = glam_release!(_active_20942, glam_args)
                                    _active_20942 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_20942_alt_20953, 0), ))
                                    (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_use_dense_20956, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_812846f1714b4fefb3a51027ede54cab(__active_20942_alt_20953, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_use_dense_20956, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, _active_20942, finch_size(__active_20942_alt_20953, 0))
                                end
                            end
                            __active_20942_in_dense_20955 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, __active_20942_use_dense_20956, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_61da4ed136c14f88a1bab6832c2c3d0a(__active_20942_use_dense_20956, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, __active_20942_in_dense_20955)
                            if __active_20942_use_dense_20956[]
                                __active_20942_use_dense_20956 = glam_release!(__active_20942_use_dense_20956, glam_args)
                                _push_pull_cost_21008 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_cost_21009 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_condition_21010 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _push_pull_condition_21010, _start_20907, D, G, ) = kernel_8074e81b633248e2ae28d13110441cf8(_active_20942, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, __G_T_21005_stored_21006, G, _G_stored_20995, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, _push_pull_cost_21008, _push_pull_cost_21009, _push_pull_condition_21010, finch_size(_active_20942, 0))
                                _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                                _push_pull_cost_21008 = glam_release!(_push_pull_cost_21008, glam_args)
                                _push_pull_cost_21009 = glam_release!(_push_pull_cost_21009, glam_args)
                                if _push_pull_condition_21010[]
                                    _push_pull_condition_21010 = glam_release!(_push_pull_condition_21010, glam_args)
                                    _D_reached_20924 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_20993, 0), ))
                                    _short_circuit_22158 = Finch.ShortCircuitScalar{Inf, Float64}()
                                    (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _D_reached_20924, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_8c0a0c33926647889f5b7e66b750c7e3(_active_20942, _G_T_20993, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _G_stored_20995, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, _D_reached_20924, _short_circuit_22158, finch_size(_active_20942, 0), finch_size(_G_T_20993, 0))
                                    _short_circuit_22158 = glam_release!(_short_circuit_22158, glam_args)
                                else
                                    _push_pull_condition_21010 = glam_release!(_push_pull_condition_21010, glam_args)
                                    _D_reached_20924 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                    (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _D_reached_20924, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_5305ff3595a548a491c8d9ebce45ad9d(_active_20942, G, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, _D_reached_20924, finch_size(_active_20942, 0), finch_size(G, 1))
                                end
                            else
                                __active_20942_use_dense_20956 = glam_release!(__active_20942_use_dense_20956, glam_args)
                                (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_9e712b9bdfdf4eaba92b5b711f7426b0(__active_20942_alt_20953, _D_bucket_20908, _D_bucket_prev_20909, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_in_dense_20955, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, finch_size(__active_20942_alt_20953, 0))
                                _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                                ___active_20942_alt_20953_stored_21012 = glam_dimension_size(__active_20942_alt_20953, 0)
                                _push_pull_cost_21015 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_cost_21016 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_condition_21017 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _push_pull_condition_21017, _start_20907, D, G, ) = kernel_47cc9c4fca9e4dad848cb5d020927fe9(_G_T_20993, ___active_20942_alt_20953_stored_21012, __G_T_21011_stored_21013, G, _G_stored_20995, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, _push_pull_cost_21015, _push_pull_cost_21016, _push_pull_condition_21017)
                                ___active_20942_alt_20953_stored_21012 = glam_release!(___active_20942_alt_20953_stored_21012, glam_args)
                                _push_pull_cost_21015 = glam_release!(_push_pull_cost_21015, glam_args)
                                _push_pull_cost_21016 = glam_release!(_push_pull_cost_21016, glam_args)
                                if _push_pull_condition_21017[]
                                    _push_pull_condition_21017 = glam_release!(_push_pull_condition_21017, glam_args)
                                    _D_reached_20924 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_20993, 0), ))
                                    _short_circuit_22305 = Finch.ShortCircuitScalar{Inf, Float64}()
                                    (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _D_reached_20924, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_9636dfd6d4164db9a631b231f6db9f0c(__active_20942_alt_20953, _G_T_20993, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_in_dense_20955, _D_bucket_prev_20909, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, _D_reached_20924, _short_circuit_22305, finch_size(__active_20942_alt_20953, 0), finch_size(_G_T_20993, 0))
                                    _short_circuit_22305 = glam_release!(_short_circuit_22305, glam_args)
                                else
                                    _push_pull_condition_21017 = glam_release!(_push_pull_condition_21017, glam_args)
                                    _D_reached_20924 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                    (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_prev_20909, _D_reached_20924, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_c62f147fda5c40c39935ac3d14eb7629(__active_20942_alt_20953, G, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_in_dense_20955, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, _D_reached_20924, finch_size(__active_20942_alt_20953, 0), finch_size(G, 1))
                                end
                            end
                            _D_bucket_20908 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_20921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_20926 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _D_bucket_20908, _D_bucket_prev_20909, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _condition_20926, _delta_20906, _hi_20923, _lo_20922, _start_20907, D, G, ) = kernel_bb0551552e154bc89eec24fbb2c48500(D, _D_reached_20924, _lo_20922, _hi_20923, _D_bucket_prev_20909, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_dense_20955, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _start_20907, G, _D_bucket_20908, _count_20921, _condition_20926, finch_size(D, 0), finch_size(_D_reached_20924, 0), finch_size(_D_bucket_20908, 0))
                            _D_reached_20924 = glam_release!(_D_reached_20924, glam_args)
                            _count_20921 = glam_release!(_count_20921, glam_args)
                        end
                        _condition_20926 = glam_release!(_condition_20926, glam_args)
                        break
                    end
                    _condition_20926 = glam_release!(_condition_20926, glam_args)
                    __active_20942_in_alt_20960 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, __active_20942_in_alt_20960, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _start_20907, D, G, ) = kernel_91c12e78049f446db19b6d7c00b46810(__active_20942_in_dense_20955, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, __active_20942_alt_20953, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _start_20907, D, G, __active_20942_in_alt_20960)
                    __active_20942_in_dense_20955 = glam_release!(__active_20942_in_dense_20955, glam_args)
                    _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                    _D_bucket_prev_20909 = glam_release!(_D_bucket_prev_20909, glam_args)
                    _hi_20923 = glam_release!(_hi_20923, glam_args)
                    _lo_20922 = glam_release!(_lo_20922, glam_args)
                    if __active_20942_in_alt_20960[]
                        __active_20942_in_alt_20960 = glam_release!(__active_20942_in_alt_20960, glam_args)
                        _active_20942 = glam_release!(_active_20942, glam_args)
                        _active_20942 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_20942_alt_20953, 0), ))
                        (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _delta_20906, _start_20907, D, G, ) = kernel_146088ef767a4bc19f19ac10862ee836(__active_20942_alt_20953, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _G_T_20993, _G_stored_20995, _bucket_20919, _delta_20906, _start_20907, D, G, _active_20942, finch_size(__active_20942_alt_20953, 0))
                        __active_20942_alt_20953 = glam_release!(__active_20942_alt_20953, glam_args)
                    else
                        __active_20942_in_alt_20960 = glam_release!(__active_20942_in_alt_20960, glam_args)
                        __active_20942_alt_20953 = glam_release!(__active_20942_alt_20953, glam_args)
                    end
                    break
                end
                _condition_20926 = glam_release!(_condition_20926, glam_args)
                _remaining_20920 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_20927 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _G_T_20993, _G_stored_20995, _active_20942, _bucket_20919, _condition_20927, _delta_20906, _start_20907, D, G, ) = kernel_5d3bb902bd944eccab21a9ae5d0c022b(_bucket_20919, D, _start_20907, _delta_20906, __G_T_20993_stored_20994, __G_T_20999_stored_21000, __G_T_21005_stored_21006, __G_T_21011_stored_21013, _G_T_20993, _G_stored_20995, _active_20942, G, _remaining_20920, _condition_20927, finch_size(D, 0))
                _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                _hi_20923 = glam_release!(_hi_20923, glam_args)
                _lo_20922 = glam_release!(_lo_20922, glam_args)
                _remaining_20920 = glam_release!(_remaining_20920, glam_args)
            end
            _condition_20927 = glam_release!(_condition_20927, glam_args)
            __G_T_20993_stored_20994 = glam_release!(__G_T_20993_stored_20994, glam_args)
            __G_T_20999_stored_21000 = glam_release!(__G_T_20999_stored_21000, glam_args)
            __G_T_21005_stored_21006 = glam_release!(__G_T_21005_stored_21006, glam_args)
            __G_T_21011_stored_21013 = glam_release!(__G_T_21011_stored_21013, glam_args)
            _G_T_20993 = glam_release!(_G_T_20993, glam_args)
            _G_stored_20995 = glam_release!(_G_stored_20995, glam_args)
            _active_20942 = glam_release!(_active_20942, glam_args)
            _bucket_20919 = glam_release!(_bucket_20919, glam_args)
            _delta_20906 = glam_release!(_delta_20906, glam_args)
            _start_20907 = glam_release!(_start_20907, glam_args)
        else
            _condition_20939 = glam_release!(_condition_20939, glam_args)
            _G_L_20912 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_20915 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_20928 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_20929 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_20938 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_20915, _G_L_20912, _bucket_20928, _condition_20938, _delta_20906, _start_20907, D, ) = kernel_deea2accf15e4c16a50fe399c09397e2(_delta_20906, G, _start_20907, D, _G_L_20912, _G_H_20915, _bucket_20928, _remaining_20929, _condition_20938, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
            _remaining_20929 = glam_release!(_remaining_20929, glam_args)
            while _condition_20938[]
                _condition_20938 = glam_release!(_condition_20938, glam_args)
                _lo_20931 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_20932 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_20908 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_20930 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_20937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_20908, _G_H_20915, _G_L_20912, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_c8fcb179d3814935985f7bb2a9e11a24(_start_20907, _bucket_20928, _delta_20906, D, _G_H_20915, _G_L_20912, _lo_20931, _hi_20932, _D_bucket_20908, _count_20930, _condition_20937, finch_size(D, 0), finch_size(_D_bucket_20908, 0))
                _count_20930 = glam_release!(_count_20930, glam_args)
                while _condition_20937[]
                    _condition_20937 = glam_release!(_condition_20937, glam_args)
                    _D_bucket_prev_20909 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_20908, 0), ))
                    _init_arg_20950 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _bucket_20928, _delta_20906, _hi_20932, _init_arg_20950, _lo_20931, _start_20907, D, ) = kernel_3ec6864cd9d64dc7a78857855fb05979(_D_bucket_20908, _G_H_20915, _G_L_20912, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _D_bucket_prev_20909, _init_arg_20950, finch_size(_D_bucket_20908, 0))
                    _active_20943 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20950[]))), Int(_init_arg_20950[])))
                    _init_arg_20950 = glam_release!(_init_arg_20950, glam_args)
                    _D_reached_20933 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_20908, 0), ))
                    _count_20930 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_20937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_20962 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _init_arg_20962, _lo_20931, _start_20907, D, ) = kernel_b28a9607e8f94a86b47f1a4adc6d1ea0(_D_bucket_20908, _G_L_20912, D, _lo_20931, _hi_20932, _D_bucket_prev_20909, _active_20943, _G_H_20915, _bucket_20928, _delta_20906, _start_20907, _D_reached_20933, _count_20930, _condition_20937, _init_arg_20962, finch_size(_D_bucket_20908, 0), finch_size(_G_L_20912, 1), finch_size(D, 0), finch_size(_D_reached_20933, 0))
                    _D_reached_20933 = glam_release!(_D_reached_20933, glam_args)
                    _active_20943 = glam_release!(_active_20943, glam_args)
                    _count_20930 = glam_release!(_count_20930, glam_args)
                    __active_20943_alt_20961 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20962[]))), Int(_init_arg_20962[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_20962[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_20962 = glam_release!(_init_arg_20962, glam_args)
                    __active_20943_in_dense_20963 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_20943_alt_20961, __active_20943_in_dense_20963, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_25bcfca4be514d159755506443d21ab5(__active_20943_alt_20961, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_in_dense_20963)
                    while _condition_20937[]
                        _condition_20937 = glam_release!(_condition_20937, glam_args)
                        _active_20943 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_20909, 0), ))
                        _D_reached_20933 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_20909, 0), ))
                        _count_20930 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_20937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_20943_alt_20961, __active_20943_in_dense_20963, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_8e231d2a4c1a43a2a8e5e627de1f7a9d(_D_bucket_prev_20909, _D_bucket_20908, _G_L_20912, D, _lo_20931, _hi_20932, __active_20943_alt_20961, __active_20943_in_dense_20963, _G_H_20915, _bucket_20928, _delta_20906, _start_20907, _active_20943, _D_reached_20933, _count_20930, _condition_20937, finch_size(_D_bucket_prev_20909, 0), finch_size(_D_bucket_20908, 0), finch_size(_G_L_20912, 1), finch_size(D, 0), finch_size(_active_20943, 0), finch_size(_D_reached_20933, 0))
                        _D_reached_20933 = glam_release!(_D_reached_20933, glam_args)
                        _count_20930 = glam_release!(_count_20930, glam_args)
                        while _condition_20937[]
                            _condition_20937 = glam_release!(_condition_20937, glam_args)
                            if __active_20943_in_dense_20963[]
                                __active_20943_in_dense_20963 = glam_release!(__active_20943_in_dense_20963, glam_args)
                                _active_20943 = glam_release!(_active_20943, glam_args)
                                _active_20943 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_20909, 0), ))
                                __active_20943_nnz_20966 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                __active_20943_use_dense_20964 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_20943_to_sparse_20965 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_20943_alt_20961, __active_20943_to_sparse_20965, __active_20943_use_dense_20964, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_3fb6dd16bebb4fd59952e988929ae776(_D_bucket_prev_20909, _D_bucket_20908, __active_20943_alt_20961, _G_H_20915, _G_L_20912, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _active_20943, __active_20943_nnz_20966, __active_20943_use_dense_20964, __active_20943_to_sparse_20965, finch_size(_D_bucket_prev_20909, 0), finch_size(_active_20943, 0))
                                __active_20943_nnz_20966 = glam_release!(__active_20943_nnz_20966, glam_args)
                                if __active_20943_to_sparse_20965[]
                                    __active_20943_to_sparse_20965 = glam_release!(__active_20943_to_sparse_20965, glam_args)
                                    __active_20943_alt_20961 = glam_release!(__active_20943_alt_20961, glam_args)
                                    __active_20943_alt_20961 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20943, 0), ))
                                    (__active_20943_alt_20961, __active_20943_use_dense_20964, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_e050fb9f603840ce975eeb9e918949d5(_active_20943, __active_20943_use_dense_20964, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_alt_20961, finch_size(_active_20943, 0))
                                else
                                    __active_20943_to_sparse_20965 = glam_release!(__active_20943_to_sparse_20965, glam_args)
                                end
                            else
                                __active_20943_in_dense_20963 = glam_release!(__active_20943_in_dense_20963, glam_args)
                                __active_20943_alt_20961 = glam_release!(__active_20943_alt_20961, glam_args)
                                __active_20943_alt_20961 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_20909, 0), ))
                                (__active_20943_alt_20961, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_99ee0f895310466aab74d2df2d7e8b82(_D_bucket_prev_20909, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_alt_20961, finch_size(_D_bucket_prev_20909, 0))
                                __active_20943_stored_20967 = glam_dimension_size(__active_20943_alt_20961, 0)
                                __active_20943_use_dense_20964 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_20943_alt_20961, __active_20943_use_dense_20964, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_1bfd73910dae43d2b607424242b975a8(__active_20943_stored_20967, __active_20943_alt_20961, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_use_dense_20964)
                                __active_20943_stored_20967 = glam_release!(__active_20943_stored_20967, glam_args)
                                if __active_20943_use_dense_20964[]
                                    _active_20943 = glam_release!(_active_20943, glam_args)
                                    _active_20943 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_20943_alt_20961, 0), ))
                                    (__active_20943_alt_20961, __active_20943_use_dense_20964, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_9fef2552f5f343fda948e7e40ed78b14(__active_20943_alt_20961, __active_20943_use_dense_20964, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _active_20943, finch_size(__active_20943_alt_20961, 0))
                                end
                            end
                            __active_20943_in_dense_20963 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_20943_alt_20961, __active_20943_in_dense_20963, __active_20943_use_dense_20964, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_2aba565ef2a54471a5a34f4ba76fd965(__active_20943_use_dense_20964, __active_20943_alt_20961, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_in_dense_20963)
                            if __active_20943_use_dense_20964[]
                                __active_20943_use_dense_20964 = glam_release!(__active_20943_use_dense_20964, glam_args)
                                _D_reached_20933 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_20912, 1), ))
                                (__active_20943_alt_20961, __active_20943_in_dense_20963, _D_bucket_prev_20909, _D_reached_20933, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_456b4e6d55744817b2cd2dded0c5ca21(_active_20943, _D_bucket_20908, _D_bucket_prev_20909, _G_L_20912, __active_20943_alt_20961, __active_20943_in_dense_20963, _G_H_20915, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _D_reached_20933, finch_size(_active_20943, 0), finch_size(_G_L_20912, 1))
                                _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                            else
                                __active_20943_use_dense_20964 = glam_release!(__active_20943_use_dense_20964, glam_args)
                                _D_reached_20933 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_20912, 1), ))
                                (__active_20943_alt_20961, __active_20943_in_dense_20963, _D_bucket_prev_20909, _D_reached_20933, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_ef02b84b5c2a4b97be3503cece240225(__active_20943_alt_20961, _D_bucket_20908, _D_bucket_prev_20909, _G_L_20912, __active_20943_in_dense_20963, _G_H_20915, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _D_reached_20933, finch_size(__active_20943_alt_20961, 0), finch_size(_G_L_20912, 1))
                                _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                            end
                            _D_bucket_20908 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_20930 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_20937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_20943_alt_20961, __active_20943_in_dense_20963, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_cbaaf42a0448428a8d875a6f193c8d58(D, _D_reached_20933, _lo_20931, _hi_20932, _D_bucket_prev_20909, __active_20943_alt_20961, __active_20943_in_dense_20963, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _start_20907, _D_bucket_20908, _count_20930, _condition_20937, finch_size(D, 0), finch_size(_D_reached_20933, 0), finch_size(_D_bucket_20908, 0))
                            _D_reached_20933 = glam_release!(_D_reached_20933, glam_args)
                            _count_20930 = glam_release!(_count_20930, glam_args)
                        end
                        _condition_20937 = glam_release!(_condition_20937, glam_args)
                        break
                    end
                    _condition_20937 = glam_release!(_condition_20937, glam_args)
                    __active_20943_in_alt_20968 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_20943_in_alt_20968, _G_H_20915, _G_L_20912, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_135778392eae4e969b9df3b5e8e5365f(__active_20943_in_dense_20963, _G_H_20915, _G_L_20912, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_in_alt_20968)
                    __active_20943_alt_20961 = glam_release!(__active_20943_alt_20961, glam_args)
                    __active_20943_in_dense_20963 = glam_release!(__active_20943_in_dense_20963, glam_args)
                    _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                    _D_bucket_prev_20909 = glam_release!(_D_bucket_prev_20909, glam_args)
                    _active_20943 = glam_release!(_active_20943, glam_args)
                    if __active_20943_in_alt_20968[]
                        __active_20943_in_alt_20968 = glam_release!(__active_20943_in_alt_20968, glam_args)
                    else
                        __active_20943_in_alt_20968 = glam_release!(__active_20943_in_alt_20968, glam_args)
                    end
                    break
                end
                _condition_20937 = glam_release!(_condition_20937, glam_args)
                _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                _D_bucket_20908 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_20908_prev_20944 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _init_arg_20951 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_20908_prev_20944, _D_bucket_20908, _G_H_20915, _G_L_20912, _bucket_20928, _delta_20906, _init_arg_20951, _start_20907, D, ) = kernel_7bfcf9e61c9f4993a47f9c35a0da1248(D, _lo_20931, _hi_20932, _G_H_20915, _G_L_20912, _bucket_20928, _delta_20906, _start_20907, _D_bucket_20908, __D_bucket_20908_prev_20944, _init_arg_20951, finch_size(D, 0), finch_size(_D_bucket_20908, 0))
                _hi_20932 = glam_release!(_hi_20932, glam_args)
                _lo_20931 = glam_release!(_lo_20931, glam_args)
                _active_20945 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20951[]))), Int(_init_arg_20951[])))
                _init_arg_20951 = glam_release!(_init_arg_20951, glam_args)
                _D_reached_heavy_20935 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_20915, 1), ))
                _remaining_20929 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_20938 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_20949 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_20908_prev_20944, _G_H_20915, _G_L_20912, _active_20945, _bucket_20928, _condition_20938, _delta_20906, _init_arg_20949, _start_20907, D, ) = kernel_8ba0208820b44deba70ea1037f3bd48a(_D_bucket_20908, _G_H_20915, D, _bucket_20928, _start_20907, _delta_20906, __D_bucket_20908_prev_20944, _G_L_20912, _active_20945, _D_reached_heavy_20935, _remaining_20929, _condition_20938, _init_arg_20949, finch_size(_D_bucket_20908, 0), finch_size(_G_H_20915, 1), finch_size(D, 0), finch_size(_D_reached_heavy_20935, 0))
                _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                _D_reached_heavy_20935 = glam_release!(_D_reached_heavy_20935, glam_args)
                _remaining_20929 = glam_release!(_remaining_20929, glam_args)
                _active_20943 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20949[]))), Int(_init_arg_20949[])))
                _init_arg_20949 = glam_release!(_init_arg_20949, glam_args)
                _init_arg_20978 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_20908_prev_20944, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _condition_20938, _delta_20906, _init_arg_20978, _start_20907, D, ) = kernel_07adea94545b41e886e5a52cc0797aae(_active_20945, __D_bucket_20908_prev_20944, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _condition_20938, _delta_20906, _start_20907, D, _init_arg_20978)
                _active_20945 = glam_release!(_active_20945, glam_args)
                __active_20945_alt_20977 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20978[]))), Int(_init_arg_20978[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_20978[])), Finch.PlusOneVector(Int64[])))
                _init_arg_20978 = glam_release!(_init_arg_20978, glam_args)
                __active_20945_in_dense_20979 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _condition_20938, _delta_20906, _start_20907, D, ) = kernel_0ae0d7ab0bc0458594c37c3691b4cfdd(__D_bucket_20908_prev_20944, __active_20945_alt_20977, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _condition_20938, _delta_20906, _start_20907, D, __active_20945_in_dense_20979)
                while _condition_20938[]
                    _condition_20938 = glam_release!(_condition_20938, glam_args)
                    _lo_20931 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_20932 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_20908 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_20930 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_20937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_2953f68429bf4156a0974cb70dbe2099(_start_20907, _bucket_20928, _delta_20906, D, __D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _lo_20931, _hi_20932, _D_bucket_20908, _count_20930, _condition_20937, finch_size(D, 0), finch_size(_D_bucket_20908, 0))
                    _count_20930 = glam_release!(_count_20930, glam_args)
                    while _condition_20937[]
                        _condition_20937 = glam_release!(_condition_20937, glam_args)
                        _D_bucket_prev_20909 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_20908, 0), ))
                        _D_reached_20933 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_20908, 0), ))
                        _count_20930 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_20937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_20970 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _D_bucket_prev_20909, _D_bucket_20908 = _D_bucket_20908, _D_bucket_prev_20909
                        (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _init_arg_20970, _lo_20931, _start_20907, D, ) = kernel_8aabfeab037041fda9a4f40bede80074(_D_bucket_20908, _G_L_20912, D, _lo_20931, _hi_20932, _active_20943, __D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _bucket_20928, _delta_20906, _start_20907, _D_bucket_prev_20909, _D_reached_20933, _count_20930, _condition_20937, _init_arg_20970, finch_size(_D_bucket_20908, 0), finch_size(_G_L_20912, 1), finch_size(D, 0), finch_size(_D_bucket_prev_20909, 0), finch_size(_D_reached_20933, 0))
                        _D_reached_20933 = glam_release!(_D_reached_20933, glam_args)
                        _count_20930 = glam_release!(_count_20930, glam_args)
                        __active_20943_alt_20969 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20970[]))), Int(_init_arg_20970[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_20970[])), Finch.PlusOneVector(Int64[])))
                        _init_arg_20970 = glam_release!(_init_arg_20970, glam_args)
                        __active_20943_in_dense_20971 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_413be11b07e54844909e38548e15380a(__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_in_dense_20971)
                        while _condition_20937[]
                            _condition_20937 = glam_release!(_condition_20937, glam_args)
                            _active_20943 = glam_release!(_active_20943, glam_args)
                            _active_20943 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_20909, 0), ))
                            _D_reached_20933 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_20909, 0), ))
                            _count_20930 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_20937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_bbe22a87e5584894bee0c2c5c95fa217(_D_bucket_prev_20909, _D_bucket_20908, _G_L_20912, D, _lo_20931, _hi_20932, __D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _bucket_20928, _delta_20906, _start_20907, _active_20943, _D_reached_20933, _count_20930, _condition_20937, finch_size(_D_bucket_prev_20909, 0), finch_size(_D_bucket_20908, 0), finch_size(_G_L_20912, 1), finch_size(D, 0), finch_size(_active_20943, 0), finch_size(_D_reached_20933, 0))
                            _D_reached_20933 = glam_release!(_D_reached_20933, glam_args)
                            _count_20930 = glam_release!(_count_20930, glam_args)
                            while _condition_20937[]
                                _condition_20937 = glam_release!(_condition_20937, glam_args)
                                if __active_20943_in_dense_20971[]
                                    __active_20943_in_dense_20971 = glam_release!(__active_20943_in_dense_20971, glam_args)
                                    _active_20943 = glam_release!(_active_20943, glam_args)
                                    _active_20943 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_20909, 0), ))
                                    __active_20943_nnz_20974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    __active_20943_use_dense_20972 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_20943_to_sparse_20973 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_to_sparse_20973, __active_20943_use_dense_20972, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_0f0cd01b99d641aab2c3f42b18da410e(_D_bucket_prev_20909, _D_bucket_20908, __D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _active_20943, __active_20943_nnz_20974, __active_20943_use_dense_20972, __active_20943_to_sparse_20973, finch_size(_D_bucket_prev_20909, 0), finch_size(_active_20943, 0))
                                    __active_20943_nnz_20974 = glam_release!(__active_20943_nnz_20974, glam_args)
                                    if __active_20943_to_sparse_20973[]
                                        __active_20943_to_sparse_20973 = glam_release!(__active_20943_to_sparse_20973, glam_args)
                                        __active_20943_alt_20969 = glam_release!(__active_20943_alt_20969, glam_args)
                                        __active_20943_alt_20969 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20943, 0), ))
                                        (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_use_dense_20972, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_0b4ab0311fb94b02a4eb7d14e7591aa7(_active_20943, __D_bucket_20908_prev_20944, __active_20943_use_dense_20972, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_alt_20969, finch_size(_active_20943, 0))
                                    else
                                        __active_20943_to_sparse_20973 = glam_release!(__active_20943_to_sparse_20973, glam_args)
                                    end
                                else
                                    __active_20943_in_dense_20971 = glam_release!(__active_20943_in_dense_20971, glam_args)
                                    __active_20943_alt_20969 = glam_release!(__active_20943_alt_20969, glam_args)
                                    __active_20943_alt_20969 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_20909, 0), ))
                                    (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_21c6a999f30c45759b6d5feeed7cb783(_D_bucket_prev_20909, _D_bucket_20908, __D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_alt_20969, finch_size(_D_bucket_prev_20909, 0))
                                    __active_20943_stored_20975 = glam_dimension_size(__active_20943_alt_20969, 0)
                                    __active_20943_use_dense_20972 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_use_dense_20972, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_4cb42f6abcfe4262bddfe539345598c9(__active_20943_stored_20975, __active_20943_alt_20969, __D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_use_dense_20972)
                                    __active_20943_stored_20975 = glam_release!(__active_20943_stored_20975, glam_args)
                                    if __active_20943_use_dense_20972[]
                                        _active_20943 = glam_release!(_active_20943, glam_args)
                                        _active_20943 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_20943_alt_20969, 0), ))
                                        (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_use_dense_20972, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_daaf3a7564e34c38a9d3e1d75a9bbdb3(__active_20943_alt_20969, __D_bucket_20908_prev_20944, __active_20943_use_dense_20972, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _active_20943, finch_size(__active_20943_alt_20969, 0))
                                    end
                                end
                                __active_20943_in_dense_20971 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20943_use_dense_20972, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_8dd5aa9c81b74feda8c63a4a8b3eca4c(__active_20943_use_dense_20972, __D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_in_dense_20971)
                                if __active_20943_use_dense_20972[]
                                    __active_20943_use_dense_20972 = glam_release!(__active_20943_use_dense_20972, glam_args)
                                    _D_reached_20933 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_20912, 1), ))
                                    (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_prev_20909, _D_reached_20933, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_244b32e0fa954dc2ac0361c20ff9baf9(_active_20943, _D_bucket_20908, _D_bucket_prev_20909, _G_L_20912, __D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _D_reached_20933, finch_size(_active_20943, 0), finch_size(_G_L_20912, 1))
                                    _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                                else
                                    __active_20943_use_dense_20972 = glam_release!(__active_20943_use_dense_20972, glam_args)
                                    _D_reached_20933 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_20912, 1), ))
                                    (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_prev_20909, _D_reached_20933, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_ffe1d0ebce254a4cabe5b41e2b526768(__active_20943_alt_20969, _D_bucket_20908, _D_bucket_prev_20909, _G_L_20912, __D_bucket_20908_prev_20944, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _D_reached_20933, finch_size(__active_20943_alt_20969, 0), finch_size(_G_L_20912, 1))
                                    _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                                end
                                _D_bucket_20908 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                _count_20930 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_20937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_519f0500c5394b0fa88509ba8245ebf8(D, _D_reached_20933, _lo_20931, _hi_20932, _D_bucket_prev_20909, __D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _start_20907, _D_bucket_20908, _count_20930, _condition_20937, finch_size(D, 0), finch_size(_D_reached_20933, 0), finch_size(_D_bucket_20908, 0))
                                _D_reached_20933 = glam_release!(_D_reached_20933, glam_args)
                                _count_20930 = glam_release!(_count_20930, glam_args)
                            end
                            _condition_20937 = glam_release!(_condition_20937, glam_args)
                            break
                        end
                        _condition_20937 = glam_release!(_condition_20937, glam_args)
                        __active_20943_in_alt_20976 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_alt_20976, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_8e66100e776c46df8c882781fad499fc(__active_20943_in_dense_20971, __D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_in_alt_20976)
                        __active_20943_in_dense_20971 = glam_release!(__active_20943_in_dense_20971, glam_args)
                        _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                        _D_bucket_prev_20909 = glam_release!(_D_bucket_prev_20909, glam_args)
                        if __active_20943_in_alt_20976[]
                            __active_20943_in_alt_20976 = glam_release!(__active_20943_in_alt_20976, glam_args)
                            _active_20943 = glam_release!(_active_20943, glam_args)
                            _active_20943 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_20943_alt_20969, 0), ))
                            (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_6e8986ea881248f7be4529c5613ef2fe(__active_20943_alt_20969, __D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _active_20943, finch_size(__active_20943_alt_20969, 0))
                            __active_20943_alt_20969 = glam_release!(__active_20943_alt_20969, glam_args)
                        else
                            __active_20943_in_alt_20976 = glam_release!(__active_20943_in_alt_20976, glam_args)
                            __active_20943_alt_20969 = glam_release!(__active_20943_alt_20969, glam_args)
                        end
                        break
                    end
                    _condition_20937 = glam_release!(_condition_20937, glam_args)
                    _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                    _D_bucket_20908 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _active_20945 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_heavy_20935 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _remaining_20929 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_20938 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _condition_20938, _delta_20906, _start_20907, D, ) = kernel_1788cdd59fc840048caf0bea3ad23417(D, _lo_20931, _hi_20932, __D_bucket_20908_prev_20944, _G_H_20915, _bucket_20928, _start_20907, _delta_20906, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_L_20912, _active_20943, _D_bucket_20908, _active_20945, _D_reached_heavy_20935, _remaining_20929, _condition_20938, finch_size(D, 0), finch_size(__D_bucket_20908_prev_20944, 0), finch_size(_G_H_20915, 1), finch_size(_active_20945, 0), finch_size(_D_reached_heavy_20935, 0))
                    _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                    _D_reached_heavy_20935 = glam_release!(_D_reached_heavy_20935, glam_args)
                    _hi_20932 = glam_release!(_hi_20932, glam_args)
                    _lo_20931 = glam_release!(_lo_20931, glam_args)
                    _remaining_20929 = glam_release!(_remaining_20929, glam_args)
                    while _condition_20938[]
                        _condition_20938 = glam_release!(_condition_20938, glam_args)
                        _lo_20931 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_20932 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_20908 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _count_20930 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_20937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_b3bfcd4a299d4a51bf1b5f196527d387(_start_20907, _bucket_20928, _delta_20906, D, __D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _lo_20931, _hi_20932, _D_bucket_20908, _count_20930, _condition_20937, finch_size(D, 0), finch_size(_D_bucket_20908, 0))
                        _count_20930 = glam_release!(_count_20930, glam_args)
                        while _condition_20937[]
                            _condition_20937 = glam_release!(_condition_20937, glam_args)
                            _D_bucket_prev_20909 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_20908, 0), ))
                            _D_reached_20933 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_20908, 0), ))
                            _count_20930 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_20937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_20970 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _D_bucket_prev_20909, _D_bucket_20908 = _D_bucket_20908, _D_bucket_prev_20909
                            (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _init_arg_20970, _lo_20931, _start_20907, D, ) = kernel_81a030b0a89d49798b4794990609d7dd(_D_bucket_20908, _G_L_20912, D, _lo_20931, _hi_20932, _active_20943, __D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _active_20945, _bucket_20928, _delta_20906, _start_20907, _D_bucket_prev_20909, _D_reached_20933, _count_20930, _condition_20937, _init_arg_20970, finch_size(_D_bucket_20908, 0), finch_size(_G_L_20912, 1), finch_size(D, 0), finch_size(_D_bucket_prev_20909, 0), finch_size(_D_reached_20933, 0))
                            _D_reached_20933 = glam_release!(_D_reached_20933, glam_args)
                            _count_20930 = glam_release!(_count_20930, glam_args)
                            __active_20943_alt_20969 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20970[]))), Int(_init_arg_20970[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_20970[])), Finch.PlusOneVector(Int64[])))
                            _init_arg_20970 = glam_release!(_init_arg_20970, glam_args)
                            __active_20943_in_dense_20971 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_47796b54e4704c9cab94b8d21cf5a4c5(__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_in_dense_20971)
                            while _condition_20937[]
                                _condition_20937 = glam_release!(_condition_20937, glam_args)
                                _active_20943 = glam_release!(_active_20943, glam_args)
                                _active_20943 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_20909, 0), ))
                                _D_reached_20933 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_20909, 0), ))
                                _count_20930 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_20937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_01d6a0502ff04927801f898fd09fae72(_D_bucket_prev_20909, _D_bucket_20908, _G_L_20912, D, _lo_20931, _hi_20932, __D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _active_20945, _bucket_20928, _delta_20906, _start_20907, _active_20943, _D_reached_20933, _count_20930, _condition_20937, finch_size(_D_bucket_prev_20909, 0), finch_size(_D_bucket_20908, 0), finch_size(_G_L_20912, 1), finch_size(D, 0), finch_size(_active_20943, 0), finch_size(_D_reached_20933, 0))
                                _D_reached_20933 = glam_release!(_D_reached_20933, glam_args)
                                _count_20930 = glam_release!(_count_20930, glam_args)
                                while _condition_20937[]
                                    _condition_20937 = glam_release!(_condition_20937, glam_args)
                                    if __active_20943_in_dense_20971[]
                                        __active_20943_in_dense_20971 = glam_release!(__active_20943_in_dense_20971, glam_args)
                                        _active_20943 = glam_release!(_active_20943, glam_args)
                                        _active_20943 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_20909, 0), ))
                                        __active_20943_nnz_20974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                        __active_20943_use_dense_20972 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_20943_to_sparse_20973 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_to_sparse_20973, __active_20943_use_dense_20972, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_ba297c4722d7433e9db8bf1706fdb158(_D_bucket_prev_20909, _D_bucket_20908, __D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _active_20943, __active_20943_nnz_20974, __active_20943_use_dense_20972, __active_20943_to_sparse_20973, finch_size(_D_bucket_prev_20909, 0), finch_size(_active_20943, 0))
                                        __active_20943_nnz_20974 = glam_release!(__active_20943_nnz_20974, glam_args)
                                        if __active_20943_to_sparse_20973[]
                                            __active_20943_to_sparse_20973 = glam_release!(__active_20943_to_sparse_20973, glam_args)
                                            __active_20943_alt_20969 = glam_release!(__active_20943_alt_20969, glam_args)
                                            __active_20943_alt_20969 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20943, 0), ))
                                            (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_use_dense_20972, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_a1063e6e54df48638235cc99efbd81d0(_active_20943, __D_bucket_20908_prev_20944, __active_20943_use_dense_20972, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_alt_20969, finch_size(_active_20943, 0))
                                        else
                                            __active_20943_to_sparse_20973 = glam_release!(__active_20943_to_sparse_20973, glam_args)
                                        end
                                    else
                                        __active_20943_in_dense_20971 = glam_release!(__active_20943_in_dense_20971, glam_args)
                                        __active_20943_alt_20969 = glam_release!(__active_20943_alt_20969, glam_args)
                                        __active_20943_alt_20969 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_20909, 0), ))
                                        (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_574b9f98690d476c9c62f07a0090d118(_D_bucket_prev_20909, _D_bucket_20908, __D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_alt_20969, finch_size(_D_bucket_prev_20909, 0))
                                        __active_20943_stored_20975 = glam_dimension_size(__active_20943_alt_20969, 0)
                                        __active_20943_use_dense_20972 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_use_dense_20972, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_2370430d7b2e4e71b6e945492b81481a(__active_20943_stored_20975, __active_20943_alt_20969, __D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_use_dense_20972)
                                        __active_20943_stored_20975 = glam_release!(__active_20943_stored_20975, glam_args)
                                        if __active_20943_use_dense_20972[]
                                            _active_20943 = glam_release!(_active_20943, glam_args)
                                            _active_20943 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_20943_alt_20969, 0), ))
                                            (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_use_dense_20972, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_411970e372664b72af95127db588d340(__active_20943_alt_20969, __D_bucket_20908_prev_20944, __active_20943_use_dense_20972, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _active_20943, finch_size(__active_20943_alt_20969, 0))
                                        end
                                    end
                                    __active_20943_in_dense_20971 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20943_use_dense_20972, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_87d1514c8c964eb08b87d68f031082c6(__active_20943_use_dense_20972, __D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_in_dense_20971)
                                    if __active_20943_use_dense_20972[]
                                        __active_20943_use_dense_20972 = glam_release!(__active_20943_use_dense_20972, glam_args)
                                        _D_reached_20933 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_20912, 1), ))
                                        (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_prev_20909, _D_reached_20933, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_6ff7b6fe071341cbbafdd4d7aec70855(_active_20943, _D_bucket_20908, _D_bucket_prev_20909, _G_L_20912, __D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _D_reached_20933, finch_size(_active_20943, 0), finch_size(_G_L_20912, 1))
                                        _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                                    else
                                        __active_20943_use_dense_20972 = glam_release!(__active_20943_use_dense_20972, glam_args)
                                        _D_reached_20933 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_20912, 1), ))
                                        (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_prev_20909, _D_reached_20933, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_3563efe95e2f4d28b5940575fd5cd113(__active_20943_alt_20969, _D_bucket_20908, _D_bucket_prev_20909, _G_L_20912, __D_bucket_20908_prev_20944, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _D_reached_20933, finch_size(__active_20943_alt_20969, 0), finch_size(_G_L_20912, 1))
                                        _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                                    end
                                    _D_bucket_20908 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                    _count_20930 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    _condition_20937 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _D_bucket_prev_20909, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _condition_20937, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_d39b910033d64177ae8588131729b10b(D, _D_reached_20933, _lo_20931, _hi_20932, _D_bucket_prev_20909, __D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_dense_20971, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, _D_bucket_20908, _count_20930, _condition_20937, finch_size(D, 0), finch_size(_D_reached_20933, 0), finch_size(_D_bucket_20908, 0))
                                    _D_reached_20933 = glam_release!(_D_reached_20933, glam_args)
                                    _count_20930 = glam_release!(_count_20930, glam_args)
                                end
                                _condition_20937 = glam_release!(_condition_20937, glam_args)
                                break
                            end
                            _condition_20937 = glam_release!(_condition_20937, glam_args)
                            __active_20943_in_alt_20976 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20943_in_alt_20976, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_14812b2e6ee94573af4006c1245c937f(__active_20943_in_dense_20971, __D_bucket_20908_prev_20944, __active_20943_alt_20969, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, __active_20943_in_alt_20976)
                            __active_20943_in_dense_20971 = glam_release!(__active_20943_in_dense_20971, glam_args)
                            _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                            _D_bucket_prev_20909 = glam_release!(_D_bucket_prev_20909, glam_args)
                            if __active_20943_in_alt_20976[]
                                __active_20943_in_alt_20976 = glam_release!(__active_20943_in_alt_20976, glam_args)
                                _active_20943 = glam_release!(_active_20943, glam_args)
                                _active_20943 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_20943_alt_20969, 0), ))
                                (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, ) = kernel_f80c857caa8d49ae89464edf367bba02(__active_20943_alt_20969, __D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20945, _bucket_20928, _delta_20906, _hi_20932, _lo_20931, _start_20907, D, _active_20943, finch_size(__active_20943_alt_20969, 0))
                                __active_20943_alt_20969 = glam_release!(__active_20943_alt_20969, glam_args)
                            else
                                __active_20943_in_alt_20976 = glam_release!(__active_20943_in_alt_20976, glam_args)
                                __active_20943_alt_20969 = glam_release!(__active_20943_alt_20969, glam_args)
                            end
                            break
                        end
                        _condition_20937 = glam_release!(_condition_20937, glam_args)
                        _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                        _D_bucket_20908 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, D, ) = kernel_53a9ced84f184cc2b888640d813c94a9(D, _lo_20931, _hi_20932, __D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, _D_bucket_20908, finch_size(D, 0))
                        _hi_20932 = glam_release!(_hi_20932, glam_args)
                        _lo_20931 = glam_release!(_lo_20931, glam_args)
                        if __active_20945_in_dense_20979[]
                            __active_20945_in_dense_20979 = glam_release!(__active_20945_in_dense_20979, glam_args)
                            _active_20945 = glam_release!(_active_20945, glam_args)
                            _active_20945 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_20908_prev_20944, 0), ))
                            __active_20945_nnz_20982 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            __active_20945_use_dense_20980 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_20945_to_sparse_20981 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_to_sparse_20981, __active_20945_use_dense_20980, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, D, ) = kernel_b1d265c92fb2471a83fb44984637ef4d(__D_bucket_20908_prev_20944, _D_bucket_20908, __active_20945_alt_20977, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _start_20907, D, _active_20945, __active_20945_nnz_20982, __active_20945_use_dense_20980, __active_20945_to_sparse_20981, finch_size(__D_bucket_20908_prev_20944, 0), finch_size(_active_20945, 0))
                            __active_20945_nnz_20982 = glam_release!(__active_20945_nnz_20982, glam_args)
                            if __active_20945_to_sparse_20981[]
                                __active_20945_to_sparse_20981 = glam_release!(__active_20945_to_sparse_20981, glam_args)
                                __active_20945_alt_20977 = glam_release!(__active_20945_alt_20977, glam_args)
                                __active_20945_alt_20977 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20945, 0), ))
                                (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_use_dense_20980, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, D, ) = kernel_8557ac9ac75d4f6da08ed351226603cc(_active_20945, __D_bucket_20908_prev_20944, __active_20945_use_dense_20980, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _start_20907, D, __active_20945_alt_20977, finch_size(_active_20945, 0))
                            else
                                __active_20945_to_sparse_20981 = glam_release!(__active_20945_to_sparse_20981, glam_args)
                            end
                        else
                            __active_20945_in_dense_20979 = glam_release!(__active_20945_in_dense_20979, glam_args)
                            __active_20945_alt_20977 = glam_release!(__active_20945_alt_20977, glam_args)
                            __active_20945_alt_20977 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_20908_prev_20944, 0), ))
                            (__D_bucket_20908_prev_20944, __active_20945_alt_20977, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, D, ) = kernel_1ba4832bceed43b699e165905456ebf6(__D_bucket_20908_prev_20944, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, D, __active_20945_alt_20977, finch_size(__D_bucket_20908_prev_20944, 0))
                            __active_20945_stored_20983 = glam_dimension_size(__active_20945_alt_20977, 0)
                            __active_20945_use_dense_20980 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_use_dense_20980, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, D, ) = kernel_dbdc4ba18e7e4a599c6887ecb31c33b1(__active_20945_stored_20983, __active_20945_alt_20977, __D_bucket_20908_prev_20944, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, D, __active_20945_use_dense_20980)
                            __active_20945_stored_20983 = glam_release!(__active_20945_stored_20983, glam_args)
                            if __active_20945_use_dense_20980[]
                                _active_20945 = glam_release!(_active_20945, glam_args)
                                _active_20945 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_20945_alt_20977, 0), ))
                                (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_use_dense_20980, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, D, ) = kernel_f6a45184e89f4f1c8bbcfc0a3d9c669f(__active_20945_alt_20977, __D_bucket_20908_prev_20944, __active_20945_use_dense_20980, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _start_20907, D, _active_20945, finch_size(__active_20945_alt_20977, 0))
                            end
                        end
                        __active_20945_in_dense_20979 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, __active_20945_use_dense_20980, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, D, ) = kernel_5bb2279beb7a4b7fa2df5fcca18c27a2(__active_20945_use_dense_20980, __D_bucket_20908_prev_20944, __active_20945_alt_20977, _D_bucket_20908, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, D, __active_20945_in_dense_20979)
                        if __active_20945_use_dense_20980[]
                            __active_20945_use_dense_20980 = glam_release!(__active_20945_use_dense_20980, glam_args)
                            _D_reached_heavy_20935 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_20915, 1), ))
                            (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_reached_heavy_20935, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, D, ) = kernel_d85137f04d9e4be588d0b47f26f094b7(_active_20945, _D_bucket_20908, __D_bucket_20908_prev_20944, _G_H_20915, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_L_20912, _active_20943, _bucket_20928, _delta_20906, _start_20907, D, _D_reached_heavy_20935, finch_size(_active_20945, 0), finch_size(_G_H_20915, 1))
                            _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                        else
                            __active_20945_use_dense_20980 = glam_release!(__active_20945_use_dense_20980, glam_args)
                            _D_reached_heavy_20935 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_20915, 1), ))
                            (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _D_reached_heavy_20935, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, D, ) = kernel_ca78cc7d25294f8b851bda24f57346f7(__active_20945_alt_20977, _D_bucket_20908, __D_bucket_20908_prev_20944, _G_H_20915, __active_20945_in_dense_20979, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _delta_20906, _start_20907, D, _D_reached_heavy_20935, finch_size(__active_20945_alt_20977, 0), finch_size(_G_H_20915, 1))
                            _D_bucket_20908 = glam_release!(_D_bucket_20908, glam_args)
                        end
                        _remaining_20929 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_20938 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _bucket_20928, _condition_20938, _delta_20906, _start_20907, D, ) = kernel_24bdcdb4f1964d77a8950396a205c5b3(D, _D_reached_heavy_20935, _bucket_20928, _start_20907, _delta_20906, __D_bucket_20908_prev_20944, __active_20945_alt_20977, __active_20945_in_dense_20979, _G_H_20915, _G_L_20912, _active_20943, _active_20945, _remaining_20929, _condition_20938, finch_size(D, 0), finch_size(_D_reached_heavy_20935, 0))
                        _D_reached_heavy_20935 = glam_release!(_D_reached_heavy_20935, glam_args)
                        _remaining_20929 = glam_release!(_remaining_20929, glam_args)
                    end
                    _condition_20938 = glam_release!(_condition_20938, glam_args)
                    break
                end
                _condition_20938 = glam_release!(_condition_20938, glam_args)
                __active_20945_in_alt_20984 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_20945_in_alt_20984, D, ) = kernel_e2204e7a2ef14c6e9dcf54376976d3f8(__active_20945_in_dense_20979, D, __active_20945_in_alt_20984)
                __D_bucket_20908_prev_20944 = glam_release!(__D_bucket_20908_prev_20944, glam_args)
                __active_20945_alt_20977 = glam_release!(__active_20945_alt_20977, glam_args)
                __active_20945_in_dense_20979 = glam_release!(__active_20945_in_dense_20979, glam_args)
                _G_H_20915 = glam_release!(_G_H_20915, glam_args)
                _G_L_20912 = glam_release!(_G_L_20912, glam_args)
                _active_20943 = glam_release!(_active_20943, glam_args)
                _active_20945 = glam_release!(_active_20945, glam_args)
                _bucket_20928 = glam_release!(_bucket_20928, glam_args)
                _delta_20906 = glam_release!(_delta_20906, glam_args)
                _start_20907 = glam_release!(_start_20907, glam_args)
                if __active_20945_in_alt_20984[]
                    __active_20945_in_alt_20984 = glam_release!(__active_20945_in_alt_20984, glam_args)
                else
                    __active_20945_in_alt_20984 = glam_release!(__active_20945_in_alt_20984, glam_args)
                end
                break
            end
            _condition_20938 = glam_release!(_condition_20938, glam_args)
            _G_H_20915 = glam_release!(_G_H_20915, glam_args)
            _G_L_20912 = glam_release!(_G_L_20912, glam_args)
            _bucket_20928 = glam_release!(_bucket_20928, glam_args)
            _delta_20906 = glam_release!(_delta_20906, glam_args)
            _start_20907 = glam_release!(_start_20907, glam_args)
        end
    else
        _condition_20941 = glam_release!(_condition_20941, glam_args)
        _changed_21045 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_21045, D, G, ) = kernel_d3e07ac4b0ec4999ba59806f9a3623f9(D, G, _changed_21045)
        while _changed_21045[]
            _changed_21045 = glam_release!(_changed_21045, glam_args)
            _D_prev_20946 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_20952 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_20946, _init_arg_20952, D, G, ) = kernel_f685a3a5cc0e4953bf50071f86f40486(D, G, _D_prev_20946, _init_arg_20952, finch_size(D, 0))
            _active_20947 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20952[]))), Int(_init_arg_20952[])))
            _init_arg_20952 = glam_release!(_init_arg_20952, glam_args)
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_20986 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_20946, _init_arg_20986, D, G, ) = kernel_c2cf799502e84957aca8c150ec587e46(D, G, _active_20947, _D_prev_20946, D_new, _init_arg_20986, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _active_20947 = glam_release!(_active_20947, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_20947_alt_20985 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20986[]))), Int(_init_arg_20986[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_20986[])), Finch.PlusOneVector(Int64[])))
            _init_arg_20986 = glam_release!(_init_arg_20986, glam_args)
            __active_20947_in_dense_20987 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_21038 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _changed_21038, D, G, ) = kernel_779b713ca7bf4e7c843db8b3dcbe0155(__active_20947_alt_20985, _D_prev_20946, D, G, __active_20947_in_dense_20987, _changed_21038)
            while _changed_21038[]
                _changed_21038 = glam_release!(_changed_21038, glam_args)
                _active_20947 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_20946, 0), ))
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_20946, 0), ))
                (__active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _active_20947, D, G, ) = kernel_04b001936e6a4927b7ee894cb1889c1e(_D_prev_20946, D, G, __active_20947_alt_20985, __active_20947_in_dense_20987, _active_20947, D_new, finch_size(_D_prev_20946, 0), finch_size(G, 1), finch_size(_active_20947, 0), finch_size(D_new, 0))
                D_new = glam_release!(D_new, glam_args)
                _G_T_21018 = glam_transpose(G, (1, 0,))
                _G_stored_21020 = glam_dimension_size(G, 1)
                __G_T_21018_stored_21019 = glam_dimension_size(_G_T_21018, 1)
                __G_T_21024_stored_21026 = glam_dimension_size(_G_T_21018, 1)
                _changed_21031 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, _changed_21031, D, G, ) = kernel_70dc9eb346be464498b6e2e8d9c8d401(__G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, G, _changed_21031)
                while _changed_21031[]
                    _changed_21031 = glam_release!(_changed_21031, glam_args)
                    __D_prev_20946_prev_21032 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_20946, 0), ))
                    (__D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, G, ) = kernel_402df46c5ebc42c6811a197004fd60f2(_D_prev_20946, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _G_T_21018, _G_stored_21020, _active_20947, D, G, __D_prev_20946_prev_21032, finch_size(_D_prev_20946, 0))
                    if __active_20947_in_dense_20987[]
                        __active_20947_in_dense_20987 = glam_release!(__active_20947_in_dense_20987, glam_args)
                        _active_20947 = glam_release!(_active_20947, glam_args)
                        _active_20947 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_20946, 0), ))
                        __active_20947_nnz_20990 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_20947_use_dense_20988 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_20947_to_sparse_20989 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_to_sparse_20989, __active_20947_use_dense_20988, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, G, ) = kernel_b5f4805f5f024d998a77c1cbc7d89167(_D_prev_20946, D, __D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, _G_T_21018, _G_stored_21020, G, _active_20947, __active_20947_nnz_20990, __active_20947_use_dense_20988, __active_20947_to_sparse_20989, finch_size(_D_prev_20946, 0), finch_size(_active_20947, 0))
                        __active_20947_nnz_20990 = glam_release!(__active_20947_nnz_20990, glam_args)
                        if __active_20947_to_sparse_20989[]
                            __active_20947_to_sparse_20989 = glam_release!(__active_20947_to_sparse_20989, glam_args)
                            __active_20947_alt_20985 = glam_release!(__active_20947_alt_20985, glam_args)
                            __active_20947_alt_20985 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20947, 0), ))
                            (__D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_use_dense_20988, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, G, ) = kernel_2a15ef63b8224f58bf98e4ea91a36c41(_active_20947, __D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_use_dense_20988, _D_prev_20946, _G_T_21018, _G_stored_21020, D, G, __active_20947_alt_20985, finch_size(_active_20947, 0))
                        else
                            __active_20947_to_sparse_20989 = glam_release!(__active_20947_to_sparse_20989, glam_args)
                        end
                    else
                        __active_20947_in_dense_20987 = glam_release!(__active_20947_in_dense_20987, glam_args)
                        __active_20947_alt_20985 = glam_release!(__active_20947_alt_20985, glam_args)
                        __active_20947_alt_20985 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_20946, 0), ))
                        (__D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, G, ) = kernel_86291c62ee91428eb64d72c74854f755(_D_prev_20946, D, __D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, _G_T_21018, _G_stored_21020, _active_20947, G, __active_20947_alt_20985, finch_size(_D_prev_20946, 0))
                        __active_20947_stored_20991 = glam_dimension_size(__active_20947_alt_20985, 0)
                        __active_20947_use_dense_20988 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_use_dense_20988, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, G, ) = kernel_3e52dc77b9a0412a89a79431ad142558(__active_20947_stored_20991, __active_20947_alt_20985, __D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, G, __active_20947_use_dense_20988)
                        __active_20947_stored_20991 = glam_release!(__active_20947_stored_20991, glam_args)
                        if __active_20947_use_dense_20988[]
                            _active_20947 = glam_release!(_active_20947, glam_args)
                            _active_20947 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_20947_alt_20985, 0), ))
                            (__D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_use_dense_20988, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, G, ) = kernel_e8c81ab8067741e881830726e1b381f0(__active_20947_alt_20985, __D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_use_dense_20988, _D_prev_20946, _G_T_21018, _G_stored_21020, D, G, _active_20947, finch_size(__active_20947_alt_20985, 0))
                        end
                    end
                    __active_20947_in_dense_20987 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, __active_20947_use_dense_20988, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, G, ) = kernel_e30a45003f724420a8361ab844ba3bb1(__active_20947_use_dense_20988, __D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, G, __active_20947_in_dense_20987)
                    if __active_20947_use_dense_20988[]
                        __active_20947_use_dense_20988 = glam_release!(__active_20947_use_dense_20988, glam_args)
                        _push_pull_cost_21021 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_21022 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_21023 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, _push_pull_condition_21023, D, G, ) = kernel_8f3f93e5aadf4f9c8bda27c5ab9fd1dc(_active_20947, D, _D_prev_20946, _G_T_21018, __G_T_21018_stored_21019, G, _G_stored_21020, __D_prev_20946_prev_21032, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _push_pull_cost_21021, _push_pull_cost_21022, _push_pull_condition_21023, finch_size(_active_20947, 0))
                        _push_pull_cost_21021 = glam_release!(_push_pull_cost_21021, glam_args)
                        _push_pull_cost_21022 = glam_release!(_push_pull_cost_21022, glam_args)
                        if _push_pull_condition_21023[]
                            _push_pull_condition_21023 = glam_release!(_push_pull_condition_21023, glam_args)
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_21018, 0), ))
                            _short_circuit_25440 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, D_new, G, ) = kernel_82d62e985d74407ab5bd8d021b3e8594(_active_20947, _G_T_21018, __D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _G_stored_21020, D, G, D_new, _short_circuit_25440, finch_size(_active_20947, 0), finch_size(_G_T_21018, 0))
                            _short_circuit_25440 = glam_release!(_short_circuit_25440, glam_args)
                        else
                            _push_pull_condition_21023 = glam_release!(_push_pull_condition_21023, glam_args)
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            (__D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, D_new, G, ) = kernel_b372cbfb938c4a02a6503152958f6462(_active_20947, G, __D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _G_T_21018, _G_stored_21020, D, D_new, finch_size(_active_20947, 0), finch_size(G, 1))
                        end
                    else
                        __active_20947_use_dense_20988 = glam_release!(__active_20947_use_dense_20988, glam_args)
                        (__D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, G, ) = kernel_fb4a98fe92ef497a9df5c831e3225dc8(__active_20947_alt_20985, D, _D_prev_20946, __D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_in_dense_20987, _G_T_21018, _G_stored_21020, _active_20947, G, finch_size(__active_20947_alt_20985, 0))
                        ___active_20947_alt_20985_stored_21025 = glam_dimension_size(__active_20947_alt_20985, 0)
                        _push_pull_cost_21028 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_21029 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_21030 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, _push_pull_condition_21030, D, G, ) = kernel_8e6dca0a8bc24065889180a0ce674c36(_G_T_21018, ___active_20947_alt_20985_stored_21025, __G_T_21024_stored_21026, G, _G_stored_21020, __D_prev_20946_prev_21032, __G_T_21018_stored_21019, __active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _active_20947, D, _push_pull_cost_21028, _push_pull_cost_21029, _push_pull_condition_21030)
                        ___active_20947_alt_20985_stored_21025 = glam_release!(___active_20947_alt_20985_stored_21025, glam_args)
                        _push_pull_cost_21028 = glam_release!(_push_pull_cost_21028, glam_args)
                        _push_pull_cost_21029 = glam_release!(_push_pull_cost_21029, glam_args)
                        if _push_pull_condition_21030[]
                            _push_pull_condition_21030 = glam_release!(_push_pull_condition_21030, glam_args)
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_21018, 0), ))
                            _short_circuit_25554 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, D_new, G, ) = kernel_719ce2c814ca4eddb973e2fc30e17c6e(__active_20947_alt_20985, _G_T_21018, __D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_in_dense_20987, _D_prev_20946, _G_stored_21020, _active_20947, D, G, D_new, _short_circuit_25554, finch_size(__active_20947_alt_20985, 0), finch_size(_G_T_21018, 0))
                            _short_circuit_25554 = glam_release!(_short_circuit_25554, glam_args)
                        else
                            _push_pull_condition_21030 = glam_release!(_push_pull_condition_21030, glam_args)
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            (__D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, D_new, G, ) = kernel_b949add62ff047459a02bf570dcf9c54(__active_20947_alt_20985, G, __D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_in_dense_20987, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, D, D_new, finch_size(__active_20947_alt_20985, 0), finch_size(G, 1))
                        end
                    end
                    __D_prev_20946_changed_21034 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_21037 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_21031 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _D_prev_20946, _G_T_21018, _G_stored_21020, _active_20947, _changed_21031, D, G, ) = kernel_2f5afef2e8fe4bf385ea2628f8e7bc57(D, D_new, _D_prev_20946, __D_prev_20946_prev_21032, __G_T_21018_stored_21019, __G_T_21024_stored_21026, __active_20947_alt_20985, __active_20947_in_dense_20987, _G_T_21018, _G_stored_21020, _active_20947, G, __D_prev_20946_changed_21034, _D_changed_21037, _changed_21031, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_20946, 0))
                    __D_prev_20946_changed_21034 = glam_release!(__D_prev_20946_changed_21034, glam_args)
                    __D_prev_20946_prev_21032 = glam_release!(__D_prev_20946_prev_21032, glam_args)
                    _D_changed_21037 = glam_release!(_D_changed_21037, glam_args)
                    D_new = glam_release!(D_new, glam_args)
                end
                _changed_21031 = glam_release!(_changed_21031, glam_args)
                break
            end
            _changed_21038 = glam_release!(_changed_21038, glam_args)
            __active_20947_in_alt_20992 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_20947_in_alt_20992, D, ) = kernel_e2204e7a2ef14c6e9dcf54376976d3f8(__active_20947_in_dense_20987, D, __active_20947_in_alt_20992)
            __active_20947_alt_20985 = glam_release!(__active_20947_alt_20985, glam_args)
            __active_20947_in_dense_20987 = glam_release!(__active_20947_in_dense_20987, glam_args)
            _D_prev_20946 = glam_release!(_D_prev_20946, glam_args)
            _active_20947 = glam_release!(_active_20947, glam_args)
            if __active_20947_in_alt_20992[]
                __active_20947_in_alt_20992 = glam_release!(__active_20947_in_alt_20992, glam_args)
            else
                __active_20947_in_alt_20992 = glam_release!(__active_20947_in_alt_20992, glam_args)
            end
            break
        end
        _changed_21045 = glam_release!(_changed_21045, glam_args)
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
