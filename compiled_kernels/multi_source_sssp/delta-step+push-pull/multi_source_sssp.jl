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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#27495 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#27496 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#27496, D, G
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
    Finch.@finch_kernel function kernel_84508801a38f42db80187edd7ee7d689(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#27456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#27457 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#27470 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#27494 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#27494, #delta#27456, #start#27457, D, G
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
    Finch.@finch_kernel function kernel_3e5433d9580646c4a72e01e81c2e51a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
# arguments: #delta#27456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#27457 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#27471 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#27472 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#27480 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#27471, #condition#27480, #delta#27456, #start#27457, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7c4fd9b5a0ae42dfb9b3270f51eb6a30(v0,v1,v2,v3,v4,v5,v6)
        v4[] <<Finch.initwrite(0)>>= 0
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 3
# arguments: #start#27457 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#27471 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#27456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#27497_stored#27498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27497 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#27499 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#27474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#27475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#27458 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#27473 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#27479 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27497_stored#27498, #D_bucket#27458, #G_T#27497, #G_stored#27499, #bucket#27471, #condition#27479, #delta#27456, #hi#27475, #lo#27474, #start#27457, D, G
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
    Finch.@finch_kernel function kernel_95cd106b792d4f7bb2f8098952d8e887(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v19,v20)
        v8[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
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
# arguments: #D_bucket#27458 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#27497 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#27497_stored#27498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#27499 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#27471 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#27456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#27475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#27457 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#27500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#27501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#27502 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27497_stored#27498, #D_bucket#27458, #D_bucket_prev#27459, #G_T#27497, #G_stored#27499, #bucket#27471, #delta#27456, #hi#27475, #lo#27474, #push_pull_condition#27502, #start#27457, D, G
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
    Finch.@finch_kernel function kernel_9c104d11048546408ac537121493ef64(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v11 .= Inf
        for v25 = 1:v15
            for v26 = 1:v16
                v11[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
            end
        end
        v12[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(finch_size(v0,1),v2[]),1))
        v13[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v3,0)),1)) * max(v4[],1))
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v2,v0,v11,v1,v4,v5,v6,v7,v8,v14,v9,v10,v3
    end
end)

# block kernel 5
# arguments: #D_bucket#27458 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#27497 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#27497_stored#27498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#27499 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#27471 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#27456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#27475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#27457 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#27476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#27709 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#27497_stored#27498, #D_bucket_prev#27459, #D_reached#27476, #G_T#27497, #G_stored#27499, #bucket#27471, #delta#27456, #hi#27475, #lo#27474, #start#27457, D, G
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
    Finch.@finch_kernel function kernel_f3ba986b59af4ba6acd6d5b8e5240a08(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: #D_bucket#27458 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#27497_stored#27498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#27497 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#27499 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#27471 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#27456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#27475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#27474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#27457 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#27476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#27497_stored#27498, #D_bucket_prev#27459, #D_reached#27476, #G_T#27497, #G_stored#27499, #bucket#27471, #delta#27456, #hi#27475, #lo#27474, #start#27457, D, G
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
    Finch.@finch_kernel function kernel_74b5fa92e881491fad6d79a769abdf64(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#27476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#27474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#27475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#27497_stored#27498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27497 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#27499 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#27471 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#27456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#27457 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#27458 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#27473 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#27479 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27497_stored#27498, #D_bucket#27458, #G_T#27497, #G_stored#27499, #bucket#27471, #condition#27479, #delta#27456, #hi#27475, #lo#27474, #start#27457, D, G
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
    Finch.@finch_kernel function kernel_bbf161a58eaa45ec9b12233297370087(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v25,v26)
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
# arguments: #bucket#27471 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#27457 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#27456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27497_stored#27498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27497 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#27499 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#27472 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#27480 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27497_stored#27498, #G_T#27497, #G_stored#27499, #bucket#27471, #condition#27480, #delta#27456, #start#27457, D, G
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
    Finch.@finch_kernel function kernel_8bc747111c6c44169e14b9908da3a3ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #delta#27456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#27457 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#27464 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#27467 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#27481 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#27482 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#27493 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#27467, #G_L#27464, #bucket#27481, #condition#27493, #delta#27456, #start#27457, D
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
    Finch.@finch_kernel function kernel_da91f6f34b07481c847ff9a254949216(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 10
# arguments: #start#27457 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#27481 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#27456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#27467 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#27464 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#27484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#27485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#27458 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#27483 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#27492 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#27458, #G_H#27467, #G_L#27464, #bucket#27481, #condition#27492, #delta#27456, #hi#27485, #lo#27484, #start#27457, D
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
    Finch.@finch_kernel function kernel_5ac4b069b2e04b6f81dcf9c2fe7438d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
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

# block kernel 11
# arguments: #D_bucket#27458 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#27464 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#27484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#27485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#27467 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#27481 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#27456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#27457 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#27486 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#27483 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#27492 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#27458, #G_H#27467, #G_L#27464, #bucket#27481, #condition#27492, #delta#27456, #hi#27485, #lo#27484, #start#27457, D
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
    Finch.@finch_kernel function kernel_4066a9cc7cf64dd69505d0c50ff2c8e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v17,v18,v21,v22,v23,v24)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#27484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#27485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#27467 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#27481 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#27457 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#27456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#27464 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#27458 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#27489 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#27482 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#27493 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#27467, #G_L#27464, #bucket#27481, #condition#27493, #delta#27456, #start#27457, D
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
    Finch.@finch_kernel function kernel_361e3978063c4806b9314d85d6687fe2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19,v20,v21)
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
# arguments: ##G_T#27503_stored#27504 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27503 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#27505 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#27509 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27503_stored#27504, #G_T#27503, #G_stored#27505, #changed#27509, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_30733912b45a48daa0ee32b0a7939d9f(v0,v1,v2,v3,v4,v5)
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#27503 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#27503_stored#27504 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#27505 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#27510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#27506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#27507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#27508 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27503_stored#27504, #D_prev#27510, #G_T#27503, #G_stored#27505, #push_pull_condition#27508, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_7c92f479b23243eb9b86d897c7aa013f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v5 .= Inf
        for v17 = 1:v9
            for v18 = 1:v10
                v5[v18,v17] <<Finch.initwrite(Inf)>>= v0[v18,v17]
            end
        end
        v6[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(finch_size(v0,1),v2[]),1))
        v7[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v3,0)),1)) * max(v4[],1))
        v8[] <<Finch.initwrite(false)>>= (v6[] <= v7[])
        return v2,v5,v1,v4,v8,v0,v3
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#27503 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#27503_stored#27504 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#27510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#27505 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#28012 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#27503_stored#27504, #D_prev#27510, #G_T#27503, #G_stored#27505, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.ShortCircuitScalar{Inf, Float64}()
        v8 = 1
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_3364fbd27eda45d58dadc2bf92cc7f03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v6 .= Inf
        for v18 = 1:v8
            for v19 = 1:v10
                v7 .= Inf
                for v20 = 1:v9
                    v7[] <<min>>= (v0[v20,v18] + v1[v20,v19])
                end
                v6[v19,v18] <<min>>= v7[]
            end
        end
        return v2,v3,v1,v4,v0,v6,v5
    end
end)

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#27503_stored#27504 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#27510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#27503 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#27505 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#27503_stored#27504, #D_prev#27510, #G_T#27503, #G_stored#27505, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_96c6b002802148e3af61a8c82bd7cbc2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        v6 .= Inf
        for v17 = 1:v7
            for v18 = 1:v8
                if !isequal(v0[v18,v17],Inf)
                    for v19 = 1:v10
                        v6[v19,v17] <<min>>= (v0[v18,v17] + v1[v19,v18])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v0,v6,v1
    end
end)

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#27510 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#27503_stored#27504 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27503 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#27505 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#27509 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27503_stored#27504, #G_T#27503, #G_stored#27505, #changed#27509, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_79af427b8b944bfc8d1d27ae1bf8ac6c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v18 = 1:v10
            for v19 = 1:v11
                v0[v19,v18] <<min>>= v1[v19,v18]
            end
        end
        v7 .= false
        for v20 = 1:v8
            for v21 = 1:v9
                v7[] |= !isequal(v0[v21,v20],v2[v21,v20])
            end
        end
        return v3,v4,v5,v7,v0,v6
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_27495, _condition_27496, _delta_27456, _start_27457, _ok_27470, _condition_27494, _bucket_27471, _remaining_27472, _condition_27480, _G_T_27497, _G_stored_27499, __G_T_27497_stored_27498, _lo_27474, _hi_27475, _D_bucket_27458, _count_27473, _condition_27479, _D_bucket_prev_27459, _push_pull_cost_27500, _push_pull_cost_27501, _push_pull_condition_27502, _D_reached_27476, _short_circuit_27709, _G_L_27464, _G_H_27467, _bucket_27481, _remaining_27482, _condition_27493, _lo_27484, _hi_27485, _count_27483, _condition_27492, _D_reached_27486, _D_reached_heavy_27489, _G_T_27503, _G_stored_27505, __G_T_27503_stored_27504, _changed_27509, _D_prev_27510, _push_pull_cost_27506, _push_pull_cost_27507, _push_pull_condition_27508, D_new, _short_circuit_28012
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_27495 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_27496 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_27496, D, G, ) = kernel_84508801a38f42db80187edd7ee7d689(S, G, D, _ok_27495, _condition_27496, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_27495 = glam_release!(_ok_27495, glam_args)
    if _condition_27496[]
        _condition_27496 = glam_release!(_condition_27496, glam_args)
        _delta_27456 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_27457 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_27470 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_27494 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_27494, _delta_27456, _start_27457, D, G, ) = kernel_3e5433d9580646c4a72e01e81c2e51a3(D, G, _delta_27456, _start_27457, _ok_27470, _condition_27494, finch_size(D, 0), finch_size(D, 1), finch_size(G, 0), finch_size(G, 1))
        _ok_27470 = glam_release!(_ok_27470, glam_args)
        if _condition_27494[]
            _condition_27494 = glam_release!(_condition_27494, glam_args)
            _bucket_27471 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_27472 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_27480 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_27471, _condition_27480, _delta_27456, _start_27457, D, G, ) = kernel_7c4fd9b5a0ae42dfb9b3270f51eb6a30(_delta_27456, _start_27457, D, G, _bucket_27471, _remaining_27472, _condition_27480)
            _remaining_27472 = glam_release!(_remaining_27472, glam_args)
            _G_T_27497 = glam_transpose(G, (1, 0,))
            _G_stored_27499 = glam_dimension_size(G, 1)
            __G_T_27497_stored_27498 = glam_dimension_size(_G_T_27497, 1)
            while _condition_27480[]
                _condition_27480 = glam_release!(_condition_27480, glam_args)
                _lo_27474 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_27475 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_27458 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_27473 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_27479 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27497_stored_27498, _D_bucket_27458, _G_T_27497, _G_stored_27499, _bucket_27471, _condition_27479, _delta_27456, _hi_27475, _lo_27474, _start_27457, D, G, ) = kernel_95cd106b792d4f7bb2f8098952d8e887(_start_27457, _bucket_27471, _delta_27456, D, __G_T_27497_stored_27498, _G_T_27497, _G_stored_27499, G, _lo_27474, _hi_27475, _D_bucket_27458, _count_27473, _condition_27479, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_27458, 0), finch_size(_D_bucket_27458, 1))
                _count_27473 = glam_release!(_count_27473, glam_args)
                while _condition_27479[]
                    _condition_27479 = glam_release!(_condition_27479, glam_args)
                    _D_bucket_prev_27459 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_27458, 0), finch_size(_D_bucket_27458, 1), ))
                    _push_pull_cost_27500 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_27501 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_27502 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27497_stored_27498, _D_bucket_27458, _D_bucket_prev_27459, _G_T_27497, _G_stored_27499, _bucket_27471, _delta_27456, _hi_27475, _lo_27474, _push_pull_condition_27502, _start_27457, D, G, ) = kernel_9c104d11048546408ac537121493ef64(_D_bucket_27458, _G_T_27497, __G_T_27497_stored_27498, G, _G_stored_27499, _bucket_27471, _delta_27456, _hi_27475, _lo_27474, _start_27457, D, _D_bucket_prev_27459, _push_pull_cost_27500, _push_pull_cost_27501, _push_pull_condition_27502, finch_size(_D_bucket_27458, 0), finch_size(_D_bucket_27458, 1))
                    _push_pull_cost_27500 = glam_release!(_push_pull_cost_27500, glam_args)
                    _push_pull_cost_27501 = glam_release!(_push_pull_cost_27501, glam_args)
                    if _push_pull_condition_27502[]
                        _push_pull_condition_27502 = glam_release!(_push_pull_condition_27502, glam_args)
                        _D_reached_27476 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_27458, 0), finch_size(_G_T_27497, 0), ))
                        _short_circuit_27709 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_27497_stored_27498, _D_bucket_prev_27459, _D_reached_27476, _G_T_27497, _G_stored_27499, _bucket_27471, _delta_27456, _hi_27475, _lo_27474, _start_27457, D, G, ) = kernel_f3ba986b59af4ba6acd6d5b8e5240a08(_D_bucket_27458, _G_T_27497, __G_T_27497_stored_27498, _D_bucket_prev_27459, _G_stored_27499, _bucket_27471, _delta_27456, _hi_27475, _lo_27474, _start_27457, D, G, _D_reached_27476, _short_circuit_27709, finch_size(_D_bucket_27458, 0), finch_size(_D_bucket_27458, 1), finch_size(_G_T_27497, 0))
                        _D_bucket_27458 = glam_release!(_D_bucket_27458, glam_args)
                        _short_circuit_27709 = glam_release!(_short_circuit_27709, glam_args)
                    else
                        _push_pull_condition_27502 = glam_release!(_push_pull_condition_27502, glam_args)
                        _D_reached_27476 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_27458, 0), finch_size(G, 1), ))
                        (__G_T_27497_stored_27498, _D_bucket_prev_27459, _D_reached_27476, _G_T_27497, _G_stored_27499, _bucket_27471, _delta_27456, _hi_27475, _lo_27474, _start_27457, D, G, ) = kernel_74b5fa92e881491fad6d79a769abdf64(_D_bucket_27458, G, __G_T_27497_stored_27498, _D_bucket_prev_27459, _G_T_27497, _G_stored_27499, _bucket_27471, _delta_27456, _hi_27475, _lo_27474, _start_27457, D, _D_reached_27476, finch_size(_D_bucket_27458, 0), finch_size(_D_bucket_27458, 1), finch_size(G, 1))
                        _D_bucket_27458 = glam_release!(_D_bucket_27458, glam_args)
                    end
                    _D_bucket_27458 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_27473 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_27479 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27497_stored_27498, _D_bucket_27458, _G_T_27497, _G_stored_27499, _bucket_27471, _condition_27479, _delta_27456, _hi_27475, _lo_27474, _start_27457, D, G, ) = kernel_bbf161a58eaa45ec9b12233297370087(D, _D_reached_27476, _lo_27474, _hi_27475, _D_bucket_prev_27459, __G_T_27497_stored_27498, _G_T_27497, _G_stored_27499, _bucket_27471, _delta_27456, _start_27457, G, _D_bucket_27458, _count_27473, _condition_27479, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_27476, 0), finch_size(_D_reached_27476, 1), finch_size(_D_bucket_27458, 0), finch_size(_D_bucket_27458, 1))
                    _D_bucket_prev_27459 = glam_release!(_D_bucket_prev_27459, glam_args)
                    _D_reached_27476 = glam_release!(_D_reached_27476, glam_args)
                    _count_27473 = glam_release!(_count_27473, glam_args)
                end
                _condition_27479 = glam_release!(_condition_27479, glam_args)
                _remaining_27472 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_27480 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27497_stored_27498, _G_T_27497, _G_stored_27499, _bucket_27471, _condition_27480, _delta_27456, _start_27457, D, G, ) = kernel_8bc747111c6c44169e14b9908da3a3ef(_bucket_27471, D, _start_27457, _delta_27456, __G_T_27497_stored_27498, _G_T_27497, _G_stored_27499, G, _remaining_27472, _condition_27480, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_27458 = glam_release!(_D_bucket_27458, glam_args)
                _hi_27475 = glam_release!(_hi_27475, glam_args)
                _lo_27474 = glam_release!(_lo_27474, glam_args)
                _remaining_27472 = glam_release!(_remaining_27472, glam_args)
            end
            _condition_27480 = glam_release!(_condition_27480, glam_args)
            __G_T_27497_stored_27498 = glam_release!(__G_T_27497_stored_27498, glam_args)
            _G_T_27497 = glam_release!(_G_T_27497, glam_args)
            _G_stored_27499 = glam_release!(_G_stored_27499, glam_args)
            _bucket_27471 = glam_release!(_bucket_27471, glam_args)
            _delta_27456 = glam_release!(_delta_27456, glam_args)
            _start_27457 = glam_release!(_start_27457, glam_args)
        else
            _condition_27494 = glam_release!(_condition_27494, glam_args)
            _G_L_27464 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_27467 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_27481 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_27482 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_27493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_27467, _G_L_27464, _bucket_27481, _condition_27493, _delta_27456, _start_27457, D, ) = kernel_da91f6f34b07481c847ff9a254949216(_delta_27456, G, _start_27457, D, _G_L_27464, _G_H_27467, _bucket_27481, _remaining_27482, _condition_27493, finch_size(G, 0), finch_size(G, 1))
            _remaining_27482 = glam_release!(_remaining_27482, glam_args)
            while _condition_27493[]
                _condition_27493 = glam_release!(_condition_27493, glam_args)
                _lo_27484 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_27485 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_27458 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_27483 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_27492 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_27458, _G_H_27467, _G_L_27464, _bucket_27481, _condition_27492, _delta_27456, _hi_27485, _lo_27484, _start_27457, D, ) = kernel_5ac4b069b2e04b6f81dcf9c2fe7438d9(_start_27457, _bucket_27481, _delta_27456, D, _G_H_27467, _G_L_27464, _lo_27484, _hi_27485, _D_bucket_27458, _count_27483, _condition_27492, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_27458, 0), finch_size(_D_bucket_27458, 1))
                _count_27483 = glam_release!(_count_27483, glam_args)
                while _condition_27492[]
                    _condition_27492 = glam_release!(_condition_27492, glam_args)
                    _D_bucket_prev_27459 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_27458, 0), finch_size(_D_bucket_27458, 1), ))
                    _D_reached_27486 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_27458, 0), finch_size(_D_bucket_27458, 1), ))
                    _count_27483 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_27492 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_bucket_prev_27459, _D_bucket_27458 = _D_bucket_27458, _D_bucket_prev_27459
                    (_D_bucket_27458, _G_H_27467, _G_L_27464, _bucket_27481, _condition_27492, _delta_27456, _hi_27485, _lo_27484, _start_27457, D, ) = kernel_4066a9cc7cf64dd69505d0c50ff2c8e9(_D_bucket_27458, _G_L_27464, D, _lo_27484, _hi_27485, _G_H_27467, _bucket_27481, _delta_27456, _start_27457, _D_bucket_prev_27459, _D_reached_27486, _count_27483, _condition_27492, finch_size(_D_bucket_27458, 0), finch_size(_D_bucket_27458, 1), finch_size(_G_L_27464, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_27459, 0), finch_size(_D_bucket_prev_27459, 1), finch_size(_D_reached_27486, 0), finch_size(_D_reached_27486, 1))
                    _D_bucket_prev_27459 = glam_release!(_D_bucket_prev_27459, glam_args)
                    _D_reached_27486 = glam_release!(_D_reached_27486, glam_args)
                    _count_27483 = glam_release!(_count_27483, glam_args)
                end
                _condition_27492 = glam_release!(_condition_27492, glam_args)
                _D_bucket_27458 = glam_release!(_D_bucket_27458, glam_args)
                _D_bucket_27458 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_heavy_27489 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_27482 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_27493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_27467, _G_L_27464, _bucket_27481, _condition_27493, _delta_27456, _start_27457, D, ) = kernel_361e3978063c4806b9314d85d6687fe2(D, _lo_27484, _hi_27485, _G_H_27467, _bucket_27481, _start_27457, _delta_27456, _G_L_27464, _D_bucket_27458, _D_reached_heavy_27489, _remaining_27482, _condition_27493, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_27467, 1), finch_size(_D_bucket_27458, 0), finch_size(_D_bucket_27458, 1), finch_size(_D_reached_heavy_27489, 0), finch_size(_D_reached_heavy_27489, 1))
                _D_bucket_27458 = glam_release!(_D_bucket_27458, glam_args)
                _D_reached_heavy_27489 = glam_release!(_D_reached_heavy_27489, glam_args)
                _hi_27485 = glam_release!(_hi_27485, glam_args)
                _lo_27484 = glam_release!(_lo_27484, glam_args)
                _remaining_27482 = glam_release!(_remaining_27482, glam_args)
            end
            _condition_27493 = glam_release!(_condition_27493, glam_args)
            _G_H_27467 = glam_release!(_G_H_27467, glam_args)
            _G_L_27464 = glam_release!(_G_L_27464, glam_args)
            _bucket_27481 = glam_release!(_bucket_27481, glam_args)
            _delta_27456 = glam_release!(_delta_27456, glam_args)
            _start_27457 = glam_release!(_start_27457, glam_args)
        end
    else
        _condition_27496 = glam_release!(_condition_27496, glam_args)
        _G_T_27503 = glam_transpose(G, (1, 0,))
        _G_stored_27505 = glam_dimension_size(G, 1)
        __G_T_27503_stored_27504 = glam_dimension_size(_G_T_27503, 1)
        _changed_27509 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_27503_stored_27504, _G_T_27503, _G_stored_27505, _changed_27509, D, G, ) = kernel_30733912b45a48daa0ee32b0a7939d9f(__G_T_27503_stored_27504, _G_T_27503, _G_stored_27505, D, G, _changed_27509)
        while _changed_27509[]
            _changed_27509 = glam_release!(_changed_27509, glam_args)
            _D_prev_27510 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _push_pull_cost_27506 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_27507 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_27508 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_27503_stored_27504, _D_prev_27510, _G_T_27503, _G_stored_27505, _push_pull_condition_27508, D, G, ) = kernel_7c92f479b23243eb9b86d897c7aa013f(D, _G_T_27503, __G_T_27503_stored_27504, G, _G_stored_27505, _D_prev_27510, _push_pull_cost_27506, _push_pull_cost_27507, _push_pull_condition_27508, finch_size(D, 0), finch_size(D, 1))
            _push_pull_cost_27506 = glam_release!(_push_pull_cost_27506, glam_args)
            _push_pull_cost_27507 = glam_release!(_push_pull_cost_27507, glam_args)
            if _push_pull_condition_27508[]
                _push_pull_condition_27508 = glam_release!(_push_pull_condition_27508, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(_G_T_27503, 0), ))
                _short_circuit_28012 = Finch.ShortCircuitScalar{Inf, Float64}()
                (__G_T_27503_stored_27504, _D_prev_27510, _G_T_27503, _G_stored_27505, D, D_new, G, ) = kernel_3364fbd27eda45d58dadc2bf92cc7f03(D, _G_T_27503, __G_T_27503_stored_27504, _D_prev_27510, _G_stored_27505, G, D_new, _short_circuit_28012, finch_size(D, 0), finch_size(D, 1), finch_size(_G_T_27503, 0))
                _short_circuit_28012 = glam_release!(_short_circuit_28012, glam_args)
            else
                _push_pull_condition_27508 = glam_release!(_push_pull_condition_27508, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(G, 1), ))
                (__G_T_27503_stored_27504, _D_prev_27510, _G_T_27503, _G_stored_27505, D, D_new, G, ) = kernel_96c6b002802148e3af61a8c82bd7cbc2(D, G, __G_T_27503_stored_27504, _D_prev_27510, _G_T_27503, _G_stored_27505, D_new, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1))
            end
            _changed_27509 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_27503_stored_27504, _G_T_27503, _G_stored_27505, _changed_27509, D, G, ) = kernel_79af427b8b944bfc8d1d27ae1bf8ac6c(D, D_new, _D_prev_27510, __G_T_27503_stored_27504, _G_T_27503, _G_stored_27505, G, _changed_27509, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _D_prev_27510 = glam_release!(_D_prev_27510, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_27509 = glam_release!(_changed_27509, glam_args)
        __G_T_27503_stored_27504 = glam_release!(__G_T_27503_stored_27504, glam_args)
        _G_T_27503 = glam_release!(_G_T_27503, glam_args)
        _G_stored_27505 = glam_release!(_G_stored_27505, glam_args)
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
