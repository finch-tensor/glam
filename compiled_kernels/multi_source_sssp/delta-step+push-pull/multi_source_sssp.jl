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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#31771 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#31772 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#31772, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#31732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#31733 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#31746 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#31770 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#31770, #delta#31732, #start#31733, D, G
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
    Finch.@finch_kernel function kernel_801fc3b3612b4525b79152c95e421b10(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
# arguments: #delta#31732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#31733 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#31747 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#31748 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#31756 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#31747, #condition#31756, #delta#31732, #start#31733, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d33989d284364bed95ab52caf4be757f(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: #start#31733 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#31747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#31732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#31773_stored#31774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#31773 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#31775 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#31750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#31751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#31734 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#31749 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#31755 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31773_stored#31774, #D_bucket#31734, #G_T#31773, #G_stored#31775, #bucket#31747, #condition#31755, #delta#31732, #hi#31751, #lo#31750, #start#31733, D, G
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
    Finch.@finch_kernel function kernel_bdb95984f1004bf2bd067ebabe24f93c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v19,v20)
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
# arguments: #D_bucket#31734 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#31773 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#31773_stored#31774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#31775 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#31747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#31732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#31751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#31750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#31733 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#31735 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#31776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#31777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#31778 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31773_stored#31774, #D_bucket#31734, #D_bucket_prev#31735, #G_T#31773, #G_stored#31775, #bucket#31747, #delta#31732, #hi#31751, #lo#31750, #push_pull_condition#31778, #start#31733, D, G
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
    Finch.@finch_kernel function kernel_706327422a5c403781013c3a372cc5e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: #D_bucket#31734 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#31773 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#31773_stored#31774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#31735 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#31775 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#31747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#31732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#31751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#31750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#31733 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#31752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#31985 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#31773_stored#31774, #D_bucket_prev#31735, #D_reached#31752, #G_T#31773, #G_stored#31775, #bucket#31747, #delta#31732, #hi#31751, #lo#31750, #start#31733, D, G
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
    Finch.@finch_kernel function kernel_ae4a71795f714033986da66832fc47b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: #D_bucket#31734 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#31773_stored#31774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#31735 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#31773 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#31775 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#31747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#31732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#31751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#31750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#31733 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#31752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#31773_stored#31774, #D_bucket_prev#31735, #D_reached#31752, #G_T#31773, #G_stored#31775, #bucket#31747, #delta#31732, #hi#31751, #lo#31750, #start#31733, D, G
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
    Finch.@finch_kernel function kernel_6fcebe3e593e414bb256d9c62e399bd0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#31752 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#31750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#31751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#31735 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#31773_stored#31774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#31773 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#31775 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#31747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#31732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#31733 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#31734 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#31749 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#31755 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31773_stored#31774, #D_bucket#31734, #G_T#31773, #G_stored#31775, #bucket#31747, #condition#31755, #delta#31732, #hi#31751, #lo#31750, #start#31733, D, G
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
    Finch.@finch_kernel function kernel_8ec6bbc6c4354419ba81429dcc5a7e7b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v25,v26)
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
# arguments: #bucket#31747 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#31733 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#31732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31773_stored#31774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#31773 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#31775 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#31748 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#31756 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31773_stored#31774, #G_T#31773, #G_stored#31775, #bucket#31747, #condition#31756, #delta#31732, #start#31733, D, G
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
    Finch.@finch_kernel function kernel_ea9bcd41db414defb68ca35d865c9b9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #delta#31732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#31733 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#31740 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#31743 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#31757 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#31758 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#31769 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#31743, #G_L#31740, #bucket#31757, #condition#31769, #delta#31732, #start#31733, D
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

# block kernel 10
# arguments: #start#31733 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#31757 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#31732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#31743 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#31740 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#31760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#31761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#31734 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#31759 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#31768 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#31734, #G_H#31743, #G_L#31740, #bucket#31757, #condition#31768, #delta#31732, #hi#31761, #lo#31760, #start#31733, D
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

# block kernel 11
# arguments: #D_bucket#31734 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#31740 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#31760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#31761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#31743 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#31757 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#31732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#31733 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#31735 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#31762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#31759 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#31768 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#31734, #G_H#31743, #G_L#31740, #bucket#31757, #condition#31768, #delta#31732, #hi#31761, #lo#31760, #start#31733, D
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
    Finch.@finch_kernel function kernel_45494aeafa8945849bf81439fa2846f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v17,v18,v21,v22,v23,v24)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#31760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#31761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#31743 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#31757 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#31733 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#31732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#31740 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#31734 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#31765 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#31758 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#31769 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#31743, #G_L#31740, #bucket#31757, #condition#31769, #delta#31732, #start#31733, D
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
    Finch.@finch_kernel function kernel_0abfe219b16a4f25867e459031b6b645(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19,v20,v21)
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
# arguments: ##G_T#31779_stored#31780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#31779 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#31781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#31785 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31779_stored#31780, #G_T#31779, #G_stored#31781, #changed#31785, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ec6184ef52194e109c65e5efe1e80a1d(v0,v1,v2,v3,v4,v5)
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#31779 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#31779_stored#31780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#31781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#31782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#31783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#31784 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31779_stored#31780, #D_prev#31786, #G_T#31779, #G_stored#31781, #push_pull_condition#31784, D, G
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
    Finch.@finch_kernel function kernel_8033a935eb304b7aa032102b1b078bdd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v5 .= Inf
        for v17 = 1:v9
            for v18 = 1:v10
                v5[v18,v17] <<Finch.initwrite(Inf)>>= v0[v18,v17]
            end
        end
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(finch_size(v0,1),v2[]),1))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v3,0)),1)) * max(v4[],1))
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v6[] <= v7[])
        return v2,v5,v1,v4,v8,v0,v3
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#31779 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#31779_stored#31780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#31781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#32288 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#31779_stored#31780, #D_prev#31786, #G_T#31779, #G_stored#31781, D, D_new, G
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
    Finch.@finch_kernel function kernel_a0ccbcd1995a46d5812dfcb0a6b54b6e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#31779_stored#31780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#31779 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#31781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#31779_stored#31780, #D_prev#31786, #G_T#31779, #G_stored#31781, D, D_new, G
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
    Finch.@finch_kernel function kernel_fcea79f8d40d4c5a81ce59caa554d23d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#31779_stored#31780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#31779 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#31781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#31785 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31779_stored#31780, #G_T#31779, #G_stored#31781, #changed#31785, D, G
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
    Finch.@finch_kernel function kernel_08dbf29888fe4571a1b197004d6fe052(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
    local D, _ok_31771, _condition_31772, _delta_31732, _start_31733, _ok_31746, _condition_31770, _bucket_31747, _remaining_31748, _condition_31756, _G_T_31773, _G_stored_31775, __G_T_31773_stored_31774, _lo_31750, _hi_31751, _D_bucket_31734, _count_31749, _condition_31755, _D_bucket_prev_31735, _push_pull_cost_31776, _push_pull_cost_31777, _push_pull_condition_31778, _D_reached_31752, _short_circuit_31985, _G_L_31740, _G_H_31743, _bucket_31757, _remaining_31758, _condition_31769, _lo_31760, _hi_31761, _count_31759, _condition_31768, _D_reached_31762, _D_reached_heavy_31765, _G_T_31779, _G_stored_31781, __G_T_31779_stored_31780, _changed_31785, _D_prev_31786, _push_pull_cost_31782, _push_pull_cost_31783, _push_pull_condition_31784, D_new, _short_circuit_32288
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_31771 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_31772 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_31772, D, G, ) = kernel_409c7afab1ee4f419de2b0be577b5309(S, G, D, _ok_31771, _condition_31772, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_31771 = glam_release!(_ok_31771, glam_args)
    if _condition_31772[]
        _condition_31772 = glam_release!(_condition_31772, glam_args)
        _delta_31732 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_31733 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_31746 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_31770 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_31770, _delta_31732, _start_31733, D, G, ) = kernel_801fc3b3612b4525b79152c95e421b10(D, G, _delta_31732, _start_31733, _ok_31746, _condition_31770, finch_size(D, 0), finch_size(D, 1), finch_size(G, 0), finch_size(G, 1))
        _ok_31746 = glam_release!(_ok_31746, glam_args)
        if _condition_31770[]
            _condition_31770 = glam_release!(_condition_31770, glam_args)
            _bucket_31747 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_31748 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_31756 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_31747, _condition_31756, _delta_31732, _start_31733, D, G, ) = kernel_d33989d284364bed95ab52caf4be757f(_delta_31732, _start_31733, D, G, _bucket_31747, _remaining_31748, _condition_31756)
            _remaining_31748 = glam_release!(_remaining_31748, glam_args)
            _G_T_31773 = glam_transpose(G, (1, 0,))
            _G_stored_31775 = glam_dimension_size(G, 1)
            __G_T_31773_stored_31774 = glam_dimension_size(_G_T_31773, 1)
            while _condition_31756[]
                _condition_31756 = glam_release!(_condition_31756, glam_args)
                _lo_31750 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_31751 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_31734 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_31749 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_31755 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_31773_stored_31774, _D_bucket_31734, _G_T_31773, _G_stored_31775, _bucket_31747, _condition_31755, _delta_31732, _hi_31751, _lo_31750, _start_31733, D, G, ) = kernel_bdb95984f1004bf2bd067ebabe24f93c(_start_31733, _bucket_31747, _delta_31732, D, __G_T_31773_stored_31774, _G_T_31773, _G_stored_31775, G, _lo_31750, _hi_31751, _D_bucket_31734, _count_31749, _condition_31755, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_31734, 0), finch_size(_D_bucket_31734, 1))
                _count_31749 = glam_release!(_count_31749, glam_args)
                while _condition_31755[]
                    _condition_31755 = glam_release!(_condition_31755, glam_args)
                    _D_bucket_prev_31735 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_31734, 0), finch_size(_D_bucket_31734, 1), ))
                    _push_pull_cost_31776 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_31777 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_31778 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31773_stored_31774, _D_bucket_31734, _D_bucket_prev_31735, _G_T_31773, _G_stored_31775, _bucket_31747, _delta_31732, _hi_31751, _lo_31750, _push_pull_condition_31778, _start_31733, D, G, ) = kernel_706327422a5c403781013c3a372cc5e3(_D_bucket_31734, _G_T_31773, __G_T_31773_stored_31774, G, _G_stored_31775, _bucket_31747, _delta_31732, _hi_31751, _lo_31750, _start_31733, D, _D_bucket_prev_31735, _push_pull_cost_31776, _push_pull_cost_31777, _push_pull_condition_31778, finch_size(_D_bucket_31734, 0), finch_size(_D_bucket_31734, 1))
                    _push_pull_cost_31776 = glam_release!(_push_pull_cost_31776, glam_args)
                    _push_pull_cost_31777 = glam_release!(_push_pull_cost_31777, glam_args)
                    if _push_pull_condition_31778[]
                        _push_pull_condition_31778 = glam_release!(_push_pull_condition_31778, glam_args)
                        _D_reached_31752 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_31734, 0), finch_size(_G_T_31773, 0), ))
                        _short_circuit_31985 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_31773_stored_31774, _D_bucket_prev_31735, _D_reached_31752, _G_T_31773, _G_stored_31775, _bucket_31747, _delta_31732, _hi_31751, _lo_31750, _start_31733, D, G, ) = kernel_ae4a71795f714033986da66832fc47b5(_D_bucket_31734, _G_T_31773, __G_T_31773_stored_31774, _D_bucket_prev_31735, _G_stored_31775, _bucket_31747, _delta_31732, _hi_31751, _lo_31750, _start_31733, D, G, _D_reached_31752, _short_circuit_31985, finch_size(_D_bucket_31734, 0), finch_size(_D_bucket_31734, 1), finch_size(_G_T_31773, 0))
                        _D_bucket_31734 = glam_release!(_D_bucket_31734, glam_args)
                        _short_circuit_31985 = glam_release!(_short_circuit_31985, glam_args)
                    else
                        _push_pull_condition_31778 = glam_release!(_push_pull_condition_31778, glam_args)
                        _D_reached_31752 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_31734, 0), finch_size(G, 1), ))
                        (__G_T_31773_stored_31774, _D_bucket_prev_31735, _D_reached_31752, _G_T_31773, _G_stored_31775, _bucket_31747, _delta_31732, _hi_31751, _lo_31750, _start_31733, D, G, ) = kernel_6fcebe3e593e414bb256d9c62e399bd0(_D_bucket_31734, G, __G_T_31773_stored_31774, _D_bucket_prev_31735, _G_T_31773, _G_stored_31775, _bucket_31747, _delta_31732, _hi_31751, _lo_31750, _start_31733, D, _D_reached_31752, finch_size(_D_bucket_31734, 0), finch_size(_D_bucket_31734, 1), finch_size(G, 1))
                        _D_bucket_31734 = glam_release!(_D_bucket_31734, glam_args)
                    end
                    _D_bucket_31734 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_31749 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_31755 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31773_stored_31774, _D_bucket_31734, _G_T_31773, _G_stored_31775, _bucket_31747, _condition_31755, _delta_31732, _hi_31751, _lo_31750, _start_31733, D, G, ) = kernel_8ec6bbc6c4354419ba81429dcc5a7e7b(D, _D_reached_31752, _lo_31750, _hi_31751, _D_bucket_prev_31735, __G_T_31773_stored_31774, _G_T_31773, _G_stored_31775, _bucket_31747, _delta_31732, _start_31733, G, _D_bucket_31734, _count_31749, _condition_31755, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_31752, 0), finch_size(_D_reached_31752, 1), finch_size(_D_bucket_31734, 0), finch_size(_D_bucket_31734, 1))
                    _D_bucket_prev_31735 = glam_release!(_D_bucket_prev_31735, glam_args)
                    _D_reached_31752 = glam_release!(_D_reached_31752, glam_args)
                    _count_31749 = glam_release!(_count_31749, glam_args)
                end
                _condition_31755 = glam_release!(_condition_31755, glam_args)
                _remaining_31748 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_31756 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_31773_stored_31774, _G_T_31773, _G_stored_31775, _bucket_31747, _condition_31756, _delta_31732, _start_31733, D, G, ) = kernel_ea9bcd41db414defb68ca35d865c9b9a(_bucket_31747, D, _start_31733, _delta_31732, __G_T_31773_stored_31774, _G_T_31773, _G_stored_31775, G, _remaining_31748, _condition_31756, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_31734 = glam_release!(_D_bucket_31734, glam_args)
                _hi_31751 = glam_release!(_hi_31751, glam_args)
                _lo_31750 = glam_release!(_lo_31750, glam_args)
                _remaining_31748 = glam_release!(_remaining_31748, glam_args)
            end
            _condition_31756 = glam_release!(_condition_31756, glam_args)
            __G_T_31773_stored_31774 = glam_release!(__G_T_31773_stored_31774, glam_args)
            _G_T_31773 = glam_release!(_G_T_31773, glam_args)
            _G_stored_31775 = glam_release!(_G_stored_31775, glam_args)
            _bucket_31747 = glam_release!(_bucket_31747, glam_args)
            _delta_31732 = glam_release!(_delta_31732, glam_args)
            _start_31733 = glam_release!(_start_31733, glam_args)
        else
            _condition_31770 = glam_release!(_condition_31770, glam_args)
            _G_L_31740 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_31743 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_31757 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_31758 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_31769 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_31743, _G_L_31740, _bucket_31757, _condition_31769, _delta_31732, _start_31733, D, ) = kernel_613dfca938784def89002218b759f794(_delta_31732, G, _start_31733, D, _G_L_31740, _G_H_31743, _bucket_31757, _remaining_31758, _condition_31769, finch_size(G, 0), finch_size(G, 1))
            _remaining_31758 = glam_release!(_remaining_31758, glam_args)
            while _condition_31769[]
                _condition_31769 = glam_release!(_condition_31769, glam_args)
                _lo_31760 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_31761 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_31734 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_31759 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_31768 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_31734, _G_H_31743, _G_L_31740, _bucket_31757, _condition_31768, _delta_31732, _hi_31761, _lo_31760, _start_31733, D, ) = kernel_f392e09281944353a23cc250a3b7c7eb(_start_31733, _bucket_31757, _delta_31732, D, _G_H_31743, _G_L_31740, _lo_31760, _hi_31761, _D_bucket_31734, _count_31759, _condition_31768, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_31734, 0), finch_size(_D_bucket_31734, 1))
                _count_31759 = glam_release!(_count_31759, glam_args)
                while _condition_31768[]
                    _condition_31768 = glam_release!(_condition_31768, glam_args)
                    _D_bucket_prev_31735 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_31734, 0), finch_size(_D_bucket_31734, 1), ))
                    _D_reached_31762 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_31734, 0), finch_size(_D_bucket_31734, 1), ))
                    _count_31759 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_31768 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_bucket_prev_31735, _D_bucket_31734 = _D_bucket_31734, _D_bucket_prev_31735
                    (_D_bucket_31734, _G_H_31743, _G_L_31740, _bucket_31757, _condition_31768, _delta_31732, _hi_31761, _lo_31760, _start_31733, D, ) = kernel_45494aeafa8945849bf81439fa2846f0(_D_bucket_31734, _G_L_31740, D, _lo_31760, _hi_31761, _G_H_31743, _bucket_31757, _delta_31732, _start_31733, _D_bucket_prev_31735, _D_reached_31762, _count_31759, _condition_31768, finch_size(_D_bucket_31734, 0), finch_size(_D_bucket_31734, 1), finch_size(_G_L_31740, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_31735, 0), finch_size(_D_bucket_prev_31735, 1), finch_size(_D_reached_31762, 0), finch_size(_D_reached_31762, 1))
                    _D_bucket_prev_31735 = glam_release!(_D_bucket_prev_31735, glam_args)
                    _D_reached_31762 = glam_release!(_D_reached_31762, glam_args)
                    _count_31759 = glam_release!(_count_31759, glam_args)
                end
                _condition_31768 = glam_release!(_condition_31768, glam_args)
                _D_bucket_31734 = glam_release!(_D_bucket_31734, glam_args)
                _D_bucket_31734 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_heavy_31765 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_31758 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_31769 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_31743, _G_L_31740, _bucket_31757, _condition_31769, _delta_31732, _start_31733, D, ) = kernel_0abfe219b16a4f25867e459031b6b645(D, _lo_31760, _hi_31761, _G_H_31743, _bucket_31757, _start_31733, _delta_31732, _G_L_31740, _D_bucket_31734, _D_reached_heavy_31765, _remaining_31758, _condition_31769, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_31743, 1), finch_size(_D_bucket_31734, 0), finch_size(_D_bucket_31734, 1), finch_size(_D_reached_heavy_31765, 0), finch_size(_D_reached_heavy_31765, 1))
                _D_bucket_31734 = glam_release!(_D_bucket_31734, glam_args)
                _D_reached_heavy_31765 = glam_release!(_D_reached_heavy_31765, glam_args)
                _hi_31761 = glam_release!(_hi_31761, glam_args)
                _lo_31760 = glam_release!(_lo_31760, glam_args)
                _remaining_31758 = glam_release!(_remaining_31758, glam_args)
            end
            _condition_31769 = glam_release!(_condition_31769, glam_args)
            _G_H_31743 = glam_release!(_G_H_31743, glam_args)
            _G_L_31740 = glam_release!(_G_L_31740, glam_args)
            _bucket_31757 = glam_release!(_bucket_31757, glam_args)
            _delta_31732 = glam_release!(_delta_31732, glam_args)
            _start_31733 = glam_release!(_start_31733, glam_args)
        end
    else
        _condition_31772 = glam_release!(_condition_31772, glam_args)
        _G_T_31779 = glam_transpose(G, (1, 0,))
        _G_stored_31781 = glam_dimension_size(G, 1)
        __G_T_31779_stored_31780 = glam_dimension_size(_G_T_31779, 1)
        _changed_31785 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_31779_stored_31780, _G_T_31779, _G_stored_31781, _changed_31785, D, G, ) = kernel_ec6184ef52194e109c65e5efe1e80a1d(__G_T_31779_stored_31780, _G_T_31779, _G_stored_31781, D, G, _changed_31785)
        while _changed_31785[]
            _changed_31785 = glam_release!(_changed_31785, glam_args)
            _D_prev_31786 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _push_pull_cost_31782 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_31783 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_31784 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_31779_stored_31780, _D_prev_31786, _G_T_31779, _G_stored_31781, _push_pull_condition_31784, D, G, ) = kernel_8033a935eb304b7aa032102b1b078bdd(D, _G_T_31779, __G_T_31779_stored_31780, G, _G_stored_31781, _D_prev_31786, _push_pull_cost_31782, _push_pull_cost_31783, _push_pull_condition_31784, finch_size(D, 0), finch_size(D, 1))
            _push_pull_cost_31782 = glam_release!(_push_pull_cost_31782, glam_args)
            _push_pull_cost_31783 = glam_release!(_push_pull_cost_31783, glam_args)
            if _push_pull_condition_31784[]
                _push_pull_condition_31784 = glam_release!(_push_pull_condition_31784, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(_G_T_31779, 0), ))
                _short_circuit_32288 = Finch.ShortCircuitScalar{Inf, Float64}()
                (__G_T_31779_stored_31780, _D_prev_31786, _G_T_31779, _G_stored_31781, D, D_new, G, ) = kernel_a0ccbcd1995a46d5812dfcb0a6b54b6e(D, _G_T_31779, __G_T_31779_stored_31780, _D_prev_31786, _G_stored_31781, G, D_new, _short_circuit_32288, finch_size(D, 0), finch_size(D, 1), finch_size(_G_T_31779, 0))
                _short_circuit_32288 = glam_release!(_short_circuit_32288, glam_args)
            else
                _push_pull_condition_31784 = glam_release!(_push_pull_condition_31784, glam_args)
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(G, 1), ))
                (__G_T_31779_stored_31780, _D_prev_31786, _G_T_31779, _G_stored_31781, D, D_new, G, ) = kernel_fcea79f8d40d4c5a81ce59caa554d23d(D, G, __G_T_31779_stored_31780, _D_prev_31786, _G_T_31779, _G_stored_31781, D_new, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1))
            end
            _changed_31785 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_31779_stored_31780, _G_T_31779, _G_stored_31781, _changed_31785, D, G, ) = kernel_08dbf29888fe4571a1b197004d6fe052(D, D_new, _D_prev_31786, __G_T_31779_stored_31780, _G_T_31779, _G_stored_31781, G, _changed_31785, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _D_prev_31786 = glam_release!(_D_prev_31786, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_31785 = glam_release!(_changed_31785, glam_args)
        __G_T_31779_stored_31780 = glam_release!(__G_T_31779_stored_31780, glam_args)
        _G_T_31779 = glam_release!(_G_T_31779, glam_args)
        _G_stored_31781 = glam_release!(_G_stored_31781, glam_args)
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
