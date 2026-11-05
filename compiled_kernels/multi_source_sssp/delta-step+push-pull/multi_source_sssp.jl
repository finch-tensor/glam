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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#36916 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#36917 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#36917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_205ca0d8a91a42139765436ed717f865(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v3 .= Inf
        for v14 = 1:v6
            for v15 = 1:v7
                v3[v15,v14] <<Finch.initwrite(Inf)>>= ifelse(v0[v15,v14],0.0,Inf)
            end
        end
        v4 .= true
        for v16 = 1:v8
            for v17 = 1:v9
                v4[] &= (0 <= v1[v17,v16])
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v3,v2,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#36877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#36878 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#36891 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#36915 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#36915, #delta#36877, #start#36878, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_3fafc33cd1e64518badd00483172d1f5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v2 .= 0.0
        v2[] <<Finch.initwrite(0.0)>>= 2.0
        v3 .= Inf
        for v10 = 1:v6
            for v11 = 1:v7
                v3[] <<min>>= v0[v11,v10]
            end
        end
        v4 .= true
        for v12 = 1:v8
            for v13 = 1:v9
                v4[] &= Finch.or(isequal(v1[v13,v12],Inf),!((v2[] <= v1[v13,v12])))
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v2,v3,v0,v1
    end
end)

# block kernel 2
# arguments: #delta#36877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#36878 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#36892 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#36893 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#36901 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#36892, #condition#36901, #delta#36877, #start#36878, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3d38f8a77c78460b896503ec8084fd18(v0,v1,v2,v3,v4,v5,v6)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 3
# arguments: #start#36878 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#36892 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#36877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#36918_stored#36919 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#36918 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#36920 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#36895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#36896 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#36879 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#36894 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#36900 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36918_stored#36919, #D_bucket#36879, #G_T#36918, #G_stored#36920, #bucket#36892, #condition#36900, #delta#36877, #hi#36896, #lo#36895, #start#36878, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_be51773040d44e8fb83e8aa3d786c253(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v19,v20)
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v10 .= Inf
        for v21 = 1:v13
            for v22 = 1:v14
                v10[v22,v21] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v22,v21] >= v8[]),(v3[v22,v21] < v9[])),v3[v22,v21],Inf)
            end
        end
        v11 .= 0
        for v23 = 1:v19
            for v24 = 1:v20
                v11[] += !isequal(v10[v24,v23],Inf)
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v4,v10,v5,v6,v1,v12,v2,v9,v8,v0,v3,v7
    end
end)

# block kernel 4
# arguments: #D_bucket#36879 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#36918 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#36918_stored#36919 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#36920 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#36892 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#36877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#36896 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#36895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#36878 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#36880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#36921 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#36922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#36923 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36918_stored#36919, #D_bucket#36879, #D_bucket_prev#36880, #G_T#36918, #G_stored#36920, #bucket#36892, #delta#36877, #hi#36896, #lo#36895, #push_pull_condition#36923, #start#36878, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_dfba13f63a514fcfade674a25f1e315a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v11 .= Inf
        for v25 = 1:v15
            for v26 = 1:v16
                v11[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
            end
        end
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(finch_size(v0,1),v2[]),1))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v3,0)),1)) * max(v4[],1))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v2,v0,v11,v1,v4,v5,v6,v7,v8,v14,v9,v10,v3
    end
end)

# block kernel 5
# arguments: #D_bucket#36879 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#36918 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#36918_stored#36919 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#36880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#36920 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#36892 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#36877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#36896 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#36895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#36878 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#36897 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#37139 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#36918_stored#36919, #D_bucket_prev#36880, #D_reached#36897, #G_T#36918, #G_stored#36920, #bucket#36892, #delta#36877, #hi#36896, #lo#36895, #start#36878, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.ShortCircuitScalar{Inf, Float64}()
        v14 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_586aaf2f3ad44d2bb0da25a731528b3a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= Inf
        for v26 = 1:v14
            for v27 = 1:v16
                v13 .= Inf
                for v28 = 1:v15
                    v13[] <<min>>= (v0[v28,v26] + v1[v28,v27])
                end
                if !isequal(v13[],Inf)
                    v12[v27,v26] <<min>>= v13[]
                end
            end
        end
        return v2,v3,v12,v1,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 6
# arguments: #D_bucket#36879 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#36918_stored#36919 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#36880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#36918 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#36920 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#36892 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#36877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#36896 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#36895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#36878 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#36897 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#36918_stored#36919, #D_bucket_prev#36880, #D_reached#36897, #G_T#36918, #G_stored#36920, #bucket#36892, #delta#36877, #hi#36896, #lo#36895, #start#36878, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_2c3d86cebdec48318cd2e93add2c4c7f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= Inf
        for v25 = 1:v13
            for v26 = 1:v14
                if !isequal(v0[v26,v25],Inf)
                    for v27 = 1:v16
                        if !isequal((v0[v26,v25] + v1[v27,v26]),Inf)
                            v12[v27,v25] <<min>>= (v0[v26,v25] + v1[v27,v26])
                        end
                    end
                end
            end
        end
        return v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11,v1
    end
end)

# block kernel 7
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#36897 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#36895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#36896 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#36880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#36918_stored#36919 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#36918 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#36920 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#36892 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#36877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#36878 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#36879 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#36894 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#36900 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36918_stored#36919, #D_bucket#36879, #G_T#36918, #G_stored#36920, #bucket#36892, #condition#36900, #delta#36877, #hi#36896, #lo#36895, #start#36878, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_f0febff3b1844c1bbe4b3117528467fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v25,v26)
        for v27 = 1:v17
            for v28 = 1:v18
                v0[v28,v27] <<min>>= v1[v28,v27]
            end
        end
        v12 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                v12[v30,v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v30,v29] >= v2[]),(v0[v30,v29] < v3[])),v0[v30,v29],Inf)
            end
        end
        v13 .= 0
        for v31 = 1:v25
            for v32 = 1:v26
                v13[] += !isequal(v12[v32,v31],v4[v32,v31])
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v5,v12,v6,v7,v8,v14,v9,v3,v2,v10,v0,v11
    end
end)

# block kernel 8
# arguments: #bucket#36892 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#36878 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#36877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36918_stored#36919 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#36918 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#36920 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#36893 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#36901 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36918_stored#36919, #G_T#36918, #G_stored#36920, #bucket#36892, #condition#36901, #delta#36877, #start#36878, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_8b78739ed5fd424980bd797a7da57fac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v0[] += 1
        v8 .= 0
        for v16 = 1:v10
            for v17 = 1:v11
                v8[] += Finch.and((v1[v17,v16] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v17,v16],Inf))
            end
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v4,v5,v6,v0,v9,v3,v2,v1,v7
    end
end)

# block kernel 9
# arguments: #delta#36877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#36878 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#36885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#36888 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#36902 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#36903 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#36914 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#36888, #G_L#36885, #bucket#36902, #condition#36914, #delta#36877, #start#36878, D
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
    Finch.@finch_kernel function kernel_69fc80b6c93d47639f528a5585dd0ca1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 10
# arguments: #start#36878 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#36902 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#36877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#36888 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#36885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#36905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#36906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#36879 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#36904 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#36913 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#36879, #G_H#36888, #G_L#36885, #bucket#36902, #condition#36913, #delta#36877, #hi#36906, #lo#36905, #start#36878, D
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
    Finch.@finch_kernel function kernel_1a8a6c3c084e4bd4a88e2e6e51ec1ece(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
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

# block kernel 11
# arguments: #D_bucket#36879 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#36885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#36905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#36906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#36888 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#36902 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#36877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#36878 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#36880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#36907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#36904 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#36913 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#36879, #G_H#36888, #G_L#36885, #bucket#36902, #condition#36913, #delta#36877, #hi#36906, #lo#36905, #start#36878, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_cd7aaeae95474b10a259ba4e502da442(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v17,v18,v21,v22,v23,v24)
        v10 .= Inf
        for v25 = 1:v21
            for v26 = 1:v22
                if !isequal(v9[v26,v25],Inf)
                    for v27 = 1:v16
                        if !isequal((v9[v26,v25] + v1[v27,v26]),Inf)
                            v10[v27,v25] <<min>>= (v9[v26,v25] + v1[v27,v26])
                        end
                    end
                end
            end
        end
        for v28 = 1:v23
            for v29 = 1:v24
                v2[v29,v28] <<min>>= v10[v29,v28]
            end
        end
        v0 .= Inf
        for v30 = 1:v17
            for v31 = 1:v18
                v0[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v31,v30] >= v3[]),(v2[v31,v30] < v4[])),v2[v31,v30],Inf)
            end
        end
        v11 .= 0
        for v32 = 1:v13
            for v33 = 1:v14
                v11[] += !isequal(v0[v33,v32],v9[v33,v32])
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v0,v5,v1,v6,v12,v7,v4,v3,v8,v2
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#36905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#36906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#36888 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#36902 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#36878 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#36877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#36885 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#36879 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#36910 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#36903 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#36914 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#36888, #G_L#36885, #bucket#36902, #condition#36914, #delta#36877, #start#36878, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v15 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_05e9606c2c3f45bbb21af4537892461e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19,v20,v21)
        v8 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                v8[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf)
            end
        end
        v9 .= Inf
        for v24 = 1:v18
            for v25 = 1:v19
                if !isequal(v8[v25,v24],Inf)
                    for v26 = 1:v15
                        if !isequal((v8[v25,v24] + v3[v26,v25]),Inf)
                            v9[v26,v24] <<min>>= (v8[v25,v24] + v3[v26,v25])
                        end
                    end
                end
            end
        end
        for v27 = 1:v20
            for v28 = 1:v21
                v0[v28,v27] <<min>>= v9[v28,v27]
            end
        end
        v4[] += 1
        v10 .= 0
        for v29 = 1:v12
            for v30 = 1:v13
                v10[] += Finch.and((v0[v30,v29] >= (v5[] + (v4[] * v6[]))),!isequal(v0[v30,v29],Inf))
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 13
# arguments: ##G_T#36924_stored#36925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#36924 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#36926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#36930 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36924_stored#36925, #G_T#36924, #G_stored#36926, #changed#36930, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_80c42d5f82104533a4a9c6127d01851b(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v6,v3,v4,v5
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#36924 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#36924_stored#36925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#36926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#36931 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#36935 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#36927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#36928 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#36929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36924_stored#36925, #D_new_prev#36935, #D_prev#36931, #G_T#36924, #G_stored#36926, #push_pull_condition#36929, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_25f9d1e5523d461c8ada234991517070(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v6 .= Inf
        for v23 = 1:v11
            for v24 = 1:v12
                v6[v24,v23] <<Finch.initwrite(Inf)>>= v0[v24,v23]
            end
        end
        v7 .= Inf
        for v25 = 1:v13
            for v26 = 1:v14
                v7[v26,v25] <<Finch.initwrite(Inf)>>= v1[v26,v25]
            end
        end
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v2,0),1)) * max(min(finch_size(v0,1),v3[]),1))
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v4,0)),1)) * max(v5[],1))
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v8[] <= v9[])
        return v3,v7,v6,v2,v5,v10,v0,v4
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#36924 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#36924_stored#36925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#36935 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#36931 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#36926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#37456 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#36924_stored#36925, #D_new_prev#36935, #D_prev#36931, #G_T#36924, #G_stored#36926, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.ShortCircuitScalar{Inf, Float64}()
        v9 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_842ef5f2ac044b34a99896cd30cbcd87(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v7 .= Inf
        for v21 = 1:v9
            for v22 = 1:v11
                v8 .= Inf
                for v23 = 1:v10
                    v8[] <<min>>= (v0[v23,v21] + v1[v23,v22])
                end
                v7[v22,v21] <<min>>= v8[]
            end
        end
        return v2,v3,v4,v1,v5,v0,v7,v6
    end
end)

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#36924_stored#36925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#36935 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#36931 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#36924 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#36926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#36924_stored#36925, #D_new_prev#36935, #D_prev#36931, #G_T#36924, #G_stored#36926, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_8f9ff5afeb894474ab9d9d63eb285028(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11)
        v7 .= Inf
        for v20 = 1:v8
            for v21 = 1:v9
                if !isequal(v0[v21,v20],Inf)
                    for v22 = 1:v11
                        v7[v22,v20] <<min>>= (v0[v21,v20] + v1[v22,v21])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v0,v7,v1
    end
end)

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#36931 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#36935 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#36924_stored#36925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#36924 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#36926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_changed#36934 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#36930 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36924_stored#36925, #G_T#36924, #G_stored#36926, #changed#36930, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_62cfba38ccfd45e4a63af7adc13017da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v23 = 1:v13
            for v24 = 1:v14
                v0[v24,v23] <<min>>= v1[v24,v23]
            end
        end
        v8 .= false
        for v25 = 1:v11
            for v26 = 1:v12
                v8[] |= !isequal(v0[v26,v25],v2[v26,v25])
            end
        end
        v9 .= false
        for v27 = 1:v13
            for v28 = 1:v14
                v9[] |= !isequal(v1[v28,v27],v3[v28,v27])
            end
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= Finch.or(v8[],v9[])
        return v4,v5,v6,v10,v0,v1,v7
    end
end)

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
    local D, _ok_36916, _condition_36917, D_new, _delta_36877, _start_36878, _ok_36891, _condition_36915, _bucket_36892, _remaining_36893, _condition_36901, _G_T_36918, _G_stored_36920, __G_T_36918_stored_36919, _lo_36895, _hi_36896, _D_bucket_36879, _count_36894, _condition_36900, _D_bucket_prev_36880, _push_pull_cost_36921, _push_pull_cost_36922, _push_pull_condition_36923, _D_reached_36897, _short_circuit_37139, _G_L_36885, _G_H_36888, _bucket_36902, _remaining_36903, _condition_36914, _lo_36905, _hi_36906, _count_36904, _condition_36913, _D_reached_36907, _D_reached_heavy_36910, _G_T_36924, _G_stored_36926, __G_T_36924_stored_36925, _changed_36930, _D_prev_36931, _D_new_prev_36935, _push_pull_cost_36927, _push_pull_cost_36928, _push_pull_condition_36929, _short_circuit_37456, _D_changed_36934, _D_new_changed_36938
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_36916 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_36917 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_36917, D, D_new, G, ) = kernel_205ca0d8a91a42139765436ed717f865(S, G, D_new, D, _ok_36916, _condition_36917, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_36916 = glam_release!(_ok_36916, glam_args)
    if _condition_36917[]
        _condition_36917 = glam_release!(_condition_36917, glam_args)
        _delta_36877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_36878 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_36891 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_36915 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_36915, _delta_36877, _start_36878, D, G, ) = kernel_3fafc33cd1e64518badd00483172d1f5(D, G, _delta_36877, _start_36878, _ok_36891, _condition_36915, finch_size(D, 0), finch_size(D, 1), finch_size(G, 0), finch_size(G, 1))
        _ok_36891 = glam_release!(_ok_36891, glam_args)
        if _condition_36915[]
            _condition_36915 = glam_release!(_condition_36915, glam_args)
            _bucket_36892 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_36893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_36901 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_36892, _condition_36901, _delta_36877, _start_36878, D, G, ) = kernel_3d38f8a77c78460b896503ec8084fd18(_delta_36877, _start_36878, D, G, _bucket_36892, _remaining_36893, _condition_36901)
            _remaining_36893 = glam_release!(_remaining_36893, glam_args)
            _G_T_36918 = glam_transpose(G, (1, 0,))
            _G_stored_36920 = glam_dimension_size(G, 1)
            __G_T_36918_stored_36919 = glam_dimension_size(_G_T_36918, 1)
            while _condition_36901[]
                _condition_36901 = glam_release!(_condition_36901, glam_args)
                _lo_36895 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_36896 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_36879 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_36894 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_36900 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_36918_stored_36919, _D_bucket_36879, _G_T_36918, _G_stored_36920, _bucket_36892, _condition_36900, _delta_36877, _hi_36896, _lo_36895, _start_36878, D, G, ) = kernel_be51773040d44e8fb83e8aa3d786c253(_start_36878, _bucket_36892, _delta_36877, D, __G_T_36918_stored_36919, _G_T_36918, _G_stored_36920, G, _lo_36895, _hi_36896, _D_bucket_36879, _count_36894, _condition_36900, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_36879, 0), finch_size(_D_bucket_36879, 1))
                _count_36894 = glam_release!(_count_36894, glam_args)
                while _condition_36900[]
                    _condition_36900 = glam_release!(_condition_36900, glam_args)
                    _D_bucket_prev_36880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_36879, 0), finch_size(_D_bucket_36879, 1), ))
                    _push_pull_cost_36921 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_36922 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_36923 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36918_stored_36919, _D_bucket_36879, _D_bucket_prev_36880, _G_T_36918, _G_stored_36920, _bucket_36892, _delta_36877, _hi_36896, _lo_36895, _push_pull_condition_36923, _start_36878, D, G, ) = kernel_dfba13f63a514fcfade674a25f1e315a(_D_bucket_36879, _G_T_36918, __G_T_36918_stored_36919, G, _G_stored_36920, _bucket_36892, _delta_36877, _hi_36896, _lo_36895, _start_36878, D, _D_bucket_prev_36880, _push_pull_cost_36921, _push_pull_cost_36922, _push_pull_condition_36923, finch_size(_D_bucket_36879, 0), finch_size(_D_bucket_36879, 1))
                    _push_pull_cost_36921 = glam_release!(_push_pull_cost_36921, glam_args)
                    _push_pull_cost_36922 = glam_release!(_push_pull_cost_36922, glam_args)
                    if _push_pull_condition_36923[]
                        _push_pull_condition_36923 = glam_release!(_push_pull_condition_36923, glam_args)
                        _D_reached_36897 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_36879, 0), finch_size(_G_T_36918, 0), ))
                        _short_circuit_37139 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_36918_stored_36919, _D_bucket_prev_36880, _D_reached_36897, _G_T_36918, _G_stored_36920, _bucket_36892, _delta_36877, _hi_36896, _lo_36895, _start_36878, D, G, ) = kernel_586aaf2f3ad44d2bb0da25a731528b3a(_D_bucket_36879, _G_T_36918, __G_T_36918_stored_36919, _D_bucket_prev_36880, _G_stored_36920, _bucket_36892, _delta_36877, _hi_36896, _lo_36895, _start_36878, D, G, _D_reached_36897, _short_circuit_37139, finch_size(_D_bucket_36879, 0), finch_size(_D_bucket_36879, 1), finch_size(_G_T_36918, 0))
                        _D_bucket_36879 = glam_release!(_D_bucket_36879, glam_args)
                        _short_circuit_37139 = glam_release!(_short_circuit_37139, glam_args)
                    else
                        _push_pull_condition_36923 = glam_release!(_push_pull_condition_36923, glam_args)
                        _D_reached_36897 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_36879, 0), finch_size(G, 1), ))
                        (__G_T_36918_stored_36919, _D_bucket_prev_36880, _D_reached_36897, _G_T_36918, _G_stored_36920, _bucket_36892, _delta_36877, _hi_36896, _lo_36895, _start_36878, D, G, ) = kernel_2c3d86cebdec48318cd2e93add2c4c7f(_D_bucket_36879, G, __G_T_36918_stored_36919, _D_bucket_prev_36880, _G_T_36918, _G_stored_36920, _bucket_36892, _delta_36877, _hi_36896, _lo_36895, _start_36878, D, _D_reached_36897, finch_size(_D_bucket_36879, 0), finch_size(_D_bucket_36879, 1), finch_size(G, 1))
                        _D_bucket_36879 = glam_release!(_D_bucket_36879, glam_args)
                    end
                    _D_bucket_36879 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_36894 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_36900 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36918_stored_36919, _D_bucket_36879, _G_T_36918, _G_stored_36920, _bucket_36892, _condition_36900, _delta_36877, _hi_36896, _lo_36895, _start_36878, D, G, ) = kernel_f0febff3b1844c1bbe4b3117528467fd(D, _D_reached_36897, _lo_36895, _hi_36896, _D_bucket_prev_36880, __G_T_36918_stored_36919, _G_T_36918, _G_stored_36920, _bucket_36892, _delta_36877, _start_36878, G, _D_bucket_36879, _count_36894, _condition_36900, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_36897, 0), finch_size(_D_reached_36897, 1), finch_size(_D_bucket_36879, 0), finch_size(_D_bucket_36879, 1))
                    _D_bucket_prev_36880 = glam_release!(_D_bucket_prev_36880, glam_args)
                    _D_reached_36897 = glam_release!(_D_reached_36897, glam_args)
                    _count_36894 = glam_release!(_count_36894, glam_args)
                end
                _condition_36900 = glam_release!(_condition_36900, glam_args)
                _remaining_36893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_36901 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_36918_stored_36919, _G_T_36918, _G_stored_36920, _bucket_36892, _condition_36901, _delta_36877, _start_36878, D, G, ) = kernel_8b78739ed5fd424980bd797a7da57fac(_bucket_36892, D, _start_36878, _delta_36877, __G_T_36918_stored_36919, _G_T_36918, _G_stored_36920, G, _remaining_36893, _condition_36901, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_36879 = glam_release!(_D_bucket_36879, glam_args)
                _hi_36896 = glam_release!(_hi_36896, glam_args)
                _lo_36895 = glam_release!(_lo_36895, glam_args)
                _remaining_36893 = glam_release!(_remaining_36893, glam_args)
            end
            _condition_36901 = glam_release!(_condition_36901, glam_args)
            __G_T_36918_stored_36919 = glam_release!(__G_T_36918_stored_36919, glam_args)
            _G_T_36918 = glam_release!(_G_T_36918, glam_args)
            _G_stored_36920 = glam_release!(_G_stored_36920, glam_args)
            _bucket_36892 = glam_release!(_bucket_36892, glam_args)
            _delta_36877 = glam_release!(_delta_36877, glam_args)
            _start_36878 = glam_release!(_start_36878, glam_args)
        else
            _condition_36915 = glam_release!(_condition_36915, glam_args)
            _G_L_36885 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_36888 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_36902 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_36903 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_36914 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_36888, _G_L_36885, _bucket_36902, _condition_36914, _delta_36877, _start_36878, D, ) = kernel_69fc80b6c93d47639f528a5585dd0ca1(_delta_36877, G, _start_36878, D, _G_L_36885, _G_H_36888, _bucket_36902, _remaining_36903, _condition_36914, finch_size(G, 0), finch_size(G, 1))
            _remaining_36903 = glam_release!(_remaining_36903, glam_args)
            while _condition_36914[]
                _condition_36914 = glam_release!(_condition_36914, glam_args)
                _lo_36905 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_36906 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_36879 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_36904 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_36913 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_36879, _G_H_36888, _G_L_36885, _bucket_36902, _condition_36913, _delta_36877, _hi_36906, _lo_36905, _start_36878, D, ) = kernel_1a8a6c3c084e4bd4a88e2e6e51ec1ece(_start_36878, _bucket_36902, _delta_36877, D, _G_H_36888, _G_L_36885, _lo_36905, _hi_36906, _D_bucket_36879, _count_36904, _condition_36913, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_36879, 0), finch_size(_D_bucket_36879, 1))
                _count_36904 = glam_release!(_count_36904, glam_args)
                while _condition_36913[]
                    _condition_36913 = glam_release!(_condition_36913, glam_args)
                    _D_bucket_prev_36880 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_36879, 0), finch_size(_D_bucket_36879, 1), ))
                    _D_reached_36907 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_36879, 0), finch_size(_D_bucket_36879, 1), ))
                    _count_36904 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_36913 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_bucket_prev_36880, _D_bucket_36879 = _D_bucket_36879, _D_bucket_prev_36880
                    (_D_bucket_36879, _G_H_36888, _G_L_36885, _bucket_36902, _condition_36913, _delta_36877, _hi_36906, _lo_36905, _start_36878, D, ) = kernel_cd7aaeae95474b10a259ba4e502da442(_D_bucket_36879, _G_L_36885, D, _lo_36905, _hi_36906, _G_H_36888, _bucket_36902, _delta_36877, _start_36878, _D_bucket_prev_36880, _D_reached_36907, _count_36904, _condition_36913, finch_size(_D_bucket_36879, 0), finch_size(_D_bucket_36879, 1), finch_size(_G_L_36885, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_36880, 0), finch_size(_D_bucket_prev_36880, 1), finch_size(_D_reached_36907, 0), finch_size(_D_reached_36907, 1))
                    _D_bucket_prev_36880 = glam_release!(_D_bucket_prev_36880, glam_args)
                    _D_reached_36907 = glam_release!(_D_reached_36907, glam_args)
                    _count_36904 = glam_release!(_count_36904, glam_args)
                end
                _condition_36913 = glam_release!(_condition_36913, glam_args)
                _D_bucket_36879 = glam_release!(_D_bucket_36879, glam_args)
                _D_bucket_36879 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_heavy_36910 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_36903 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_36914 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_36888, _G_L_36885, _bucket_36902, _condition_36914, _delta_36877, _start_36878, D, ) = kernel_05e9606c2c3f45bbb21af4537892461e(D, _lo_36905, _hi_36906, _G_H_36888, _bucket_36902, _start_36878, _delta_36877, _G_L_36885, _D_bucket_36879, _D_reached_heavy_36910, _remaining_36903, _condition_36914, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_36888, 1), finch_size(_D_bucket_36879, 0), finch_size(_D_bucket_36879, 1), finch_size(_D_reached_heavy_36910, 0), finch_size(_D_reached_heavy_36910, 1))
                _D_bucket_36879 = glam_release!(_D_bucket_36879, glam_args)
                _D_reached_heavy_36910 = glam_release!(_D_reached_heavy_36910, glam_args)
                _hi_36906 = glam_release!(_hi_36906, glam_args)
                _lo_36905 = glam_release!(_lo_36905, glam_args)
                _remaining_36903 = glam_release!(_remaining_36903, glam_args)
            end
            _condition_36914 = glam_release!(_condition_36914, glam_args)
            _G_H_36888 = glam_release!(_G_H_36888, glam_args)
            _G_L_36885 = glam_release!(_G_L_36885, glam_args)
            _bucket_36902 = glam_release!(_bucket_36902, glam_args)
            _delta_36877 = glam_release!(_delta_36877, glam_args)
            _start_36878 = glam_release!(_start_36878, glam_args)
        end
    else
        _condition_36917 = glam_release!(_condition_36917, glam_args)
        _G_T_36924 = glam_transpose(G, (1, 0,))
        _G_stored_36926 = glam_dimension_size(G, 1)
        __G_T_36924_stored_36925 = glam_dimension_size(_G_T_36924, 1)
        _changed_36930 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_36924_stored_36925, _G_T_36924, _G_stored_36926, _changed_36930, D, D_new, G, ) = kernel_80c42d5f82104533a4a9c6127d01851b(__G_T_36924_stored_36925, _G_T_36924, _G_stored_36926, D, D_new, G, _changed_36930)
        while _changed_36930[]
            _changed_36930 = glam_release!(_changed_36930, glam_args)
            _D_prev_36931 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _D_new_prev_36935 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D_new, 0), finch_size(D_new, 1), ))
            _push_pull_cost_36927 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_36928 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_36929 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_36924_stored_36925, _D_new_prev_36935, _D_prev_36931, _G_T_36924, _G_stored_36926, _push_pull_condition_36929, D, G, ) = kernel_25f9d1e5523d461c8ada234991517070(D, D_new, _G_T_36924, __G_T_36924_stored_36925, G, _G_stored_36926, _D_prev_36931, _D_new_prev_36935, _push_pull_cost_36927, _push_pull_cost_36928, _push_pull_condition_36929, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _push_pull_cost_36927 = glam_release!(_push_pull_cost_36927, glam_args)
            _push_pull_cost_36928 = glam_release!(_push_pull_cost_36928, glam_args)
            if _push_pull_condition_36929[]
                _push_pull_condition_36929 = glam_release!(_push_pull_condition_36929, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(_G_T_36924, 0), ))
                _short_circuit_37456 = Finch.ShortCircuitScalar{Inf, Float64}()
                (__G_T_36924_stored_36925, _D_new_prev_36935, _D_prev_36931, _G_T_36924, _G_stored_36926, D, D_new, G, ) = kernel_842ef5f2ac044b34a99896cd30cbcd87(D, _G_T_36924, __G_T_36924_stored_36925, _D_new_prev_36935, _D_prev_36931, _G_stored_36926, G, D_new, _short_circuit_37456, finch_size(D, 0), finch_size(D, 1), finch_size(_G_T_36924, 0))
                _short_circuit_37456 = glam_release!(_short_circuit_37456, glam_args)
            else
                _push_pull_condition_36929 = glam_release!(_push_pull_condition_36929, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(G, 1), ))
                (__G_T_36924_stored_36925, _D_new_prev_36935, _D_prev_36931, _G_T_36924, _G_stored_36926, D, D_new, G, ) = kernel_8f9ff5afeb894474ab9d9d63eb285028(D, G, __G_T_36924_stored_36925, _D_new_prev_36935, _D_prev_36931, _G_T_36924, _G_stored_36926, D_new, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1))
            end
            _D_changed_36934 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _D_new_changed_36938 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_36930 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_36924_stored_36925, _G_T_36924, _G_stored_36926, _changed_36930, D, D_new, G, ) = kernel_62cfba38ccfd45e4a63af7adc13017da(D, D_new, _D_prev_36931, _D_new_prev_36935, __G_T_36924_stored_36925, _G_T_36924, _G_stored_36926, G, _D_changed_36934, _D_new_changed_36938, _changed_36930, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _D_changed_36934 = glam_release!(_D_changed_36934, glam_args)
            _D_new_changed_36938 = glam_release!(_D_new_changed_36938, glam_args)
            _D_new_prev_36935 = glam_release!(_D_new_prev_36935, glam_args)
            _D_prev_36931 = glam_release!(_D_prev_36931, glam_args)
        end
        _changed_36930 = glam_release!(_changed_36930, glam_args)
        __G_T_36924_stored_36925 = glam_release!(__G_T_36924_stored_36925, glam_args)
        _G_T_36924 = glam_release!(_G_T_36924, glam_args)
        _G_stored_36926 = glam_release!(_G_stored_36926, glam_args)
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
