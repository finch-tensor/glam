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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#37604 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#37605 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#37611_alt#37658_stored#37699, ##active#37611_nnz#37664, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, #condition#37605, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_91f2be7690dd40e7a84c4c0570d1f618(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v13 .= Inf
        for v22 = 1:v16
            for v23 = 1:v17
                v13[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(v0[v23,v22],0.0,Inf)
            end
        end
        v14 .= true
        for v24 = 1:v18
            for v25 = 1:v19
                v14[] &= (0 <= v1[v25,v24])
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v14[]
        return v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#37569 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#37570 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#37565, #init_arg#37569, #init_arg#37570, #start#37566, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_bd050576b6ee4bc49330376f95ec8dc9(v0,v1,v2,v3,v4,v5,v6,v7)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#37579 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#37603 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#37567, #condition#37603, #delta#37565, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_c9a80110572c48b8a996b2d6ac9a8f0b(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#37581 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37589 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#37612 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#37613 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#37580, #condition#37589, #delta#37565, #init_arg#37612, #init_arg#37613, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_e0fd646ef84a4231b859812c6d2472c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
# arguments: #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#37582 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37588 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, #D_bucket#37567, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #condition#37588, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_40eb6360f43a4f30ad72a323774ba004(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v25,v26)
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
# arguments: #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#37670 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#37672 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, #D_bucket#37567, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #push_pull_condition#37672, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_d76ba5b18d3b4333a72a34081cfca418(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37585 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#38132 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, #D_bucket_prev#37568, #D_reached#37585, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_e9ce896f6e8d49c2908b0a348b98987b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37585 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, #D_bucket_prev#37568, #D_reached#37585, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_532014372ecb47c2b349b73dc191c1fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37585 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#37582 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37588 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#37623 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#37624 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, #D_bucket#37567, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #condition#37588, #delta#37565, #hi#37584, #init_arg#37623, #init_arg#37624, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_aeff334eb29e4815876032d6a24b5fa6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v33,v34)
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
# arguments: ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37588 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_dense#37625, #D_bucket#37567, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #condition#37588, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_747f1716f0b7483bb7f3ea8c7bf2987d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 10
# arguments: #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#37676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#37678 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_dense#37625, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #push_pull_condition#37678, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_e7162a3da85e435db055ab0f67fbb1e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v33,v34)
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
# arguments: #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37585 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#38451 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_dense#37625, #D_bucket_prev#37568, #D_reached#37585, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_d3f49b249a18454987ce535a46ea6018(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37585 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_dense#37625, #D_bucket_prev#37568, #D_reached#37585, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_6bf6e9ee6c364df3a3352fa9f70cc024(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37585 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#37582 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37588 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_dense#37625, #D_bucket#37567, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #condition#37588, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_acc5eb1ccf5e498c927ca95661945119(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v35,v36)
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
# arguments: #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_nnz#37628 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37606_use_dense#37626 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37606_to_sparse#37627 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_to_sparse#37627, ##active#37606_use_dense#37626, #D_bucket#37567, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_a1653095e8b8479980baa12675f3d218(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v32,v33)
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
# arguments: #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_use_dense#37626 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_use_dense#37626, #D_bucket#37567, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_881d0271a8194d37830bfdf319408f3c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, #D_bucket#37567, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_3f248091d7d641fdb6054a5b8d48db67(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: ##active#37606_stored#37629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_use_dense#37626 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_use_dense#37626, #D_bucket#37567, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_49c4bf6328ed47d2b31e87ad19608afa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v1,v18,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 18
# arguments: ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_use_dense#37626 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_use_dense#37626, #D_bucket#37567, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_aef6edb49710451e8f82af2d1733594d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: ##active#37606_use_dense#37626 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_dense#37625, ##active#37606_use_dense#37626, #D_bucket#37567, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_60a9415f1da043a086b93aab44211699(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v18,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 20
# arguments: #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#37682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37683 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#37684 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_dense#37625, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #push_pull_condition#37684, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_26920cb5574c4073b36c3da334aa8be7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37585 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#39114 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_dense#37625, #D_bucket_prev#37568, #D_reached#37585, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
# reuses kernel_d3f49b249a18454987ce535a46ea6018

# block kernel 22
# arguments: #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37585 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_dense#37625, #D_bucket_prev#37568, #D_reached#37585, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
# reuses kernel_6bf6e9ee6c364df3a3352fa9f70cc024

# block kernel 23
# arguments: ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_dense#37625, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_a6817f1bbdfc4b7cab86817359e3ca63(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#37606_alt#37622_stored#37686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#37689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37690 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#37691 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_dense#37625, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #push_pull_condition#37691, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_94746876873343c19d12884b7af5bf12(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37585 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#39277 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_dense#37625, #D_bucket_prev#37568, #D_reached#37585, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_138fabfaf1df4afd8b47bb56ff410fae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37585 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_dense#37625, #D_bucket_prev#37568, #D_reached#37585, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_d961e3b7f3d14184987af9b66a6ac6c5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37585 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#37583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#37582 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37588 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_dense#37625, #D_bucket#37567, #D_bucket_prev#37568, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #condition#37588, #delta#37565, #hi#37584, #lo#37583, #start#37566, D, G
# reuses kernel_acc5eb1ccf5e498c927ca95661945119

# block kernel 28
# arguments: ##active#37606_in_dense#37625 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37606_in_alt#37630 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, ##active#37606_alt#37622, ##active#37606_in_alt#37630, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_3b6e3efc90de48609c6975cb28af2761(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 29
# arguments: ##active#37606_alt#37622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #delta#37565, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_b7cba415c7c94b4cafe165fb7422d497(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #bucket#37580 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37667_stored#37668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37673_stored#37674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37679_stored#37680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37685_stored#37687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#37667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37606 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#37581 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37589 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#37667_stored#37668, ##G_T#37673_stored#37674, ##G_T#37679_stored#37680, ##G_T#37685_stored#37687, #G_T#37667, #G_stored#37669, #active#37606, #bucket#37580, #condition#37589, #delta#37565, #start#37566, D, G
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
    Finch.@finch_kernel function kernel_6ac4f7e7635b4733be64b30de629791d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#37591 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37602 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#37576, #G_L#37573, #bucket#37590, #condition#37602, #delta#37565, #start#37566, D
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

# block kernel 32
# arguments: #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#37592 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#37567, #G_H#37576, #G_L#37573, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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

# block kernel 33
# arguments: #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#37616 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#37617 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #bucket#37590, #delta#37565, #hi#37594, #init_arg#37616, #init_arg#37617, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_8e3d1521048f432fa2446640249c1df7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#37592 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#37632 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#37633 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #init_arg#37632, #init_arg#37633, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_3ac61056bc134ef7a6c3f6bb4a95342f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v21,v28,v29)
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
# arguments: ##active#37607_alt#37631 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37634 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#37607_alt#37631, ##active#37607_in_dense#37634, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_0310235b311f418d8ae7fc6c5180818f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 36
# arguments: #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37607_alt#37631 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37634 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#37592 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#37607_alt#37631, ##active#37607_in_dense#37634, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_0bc1f76d67404c69bfd08581d698f4fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v22,v23,v28,v29,v30,v31)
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
# arguments: #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37631 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_nnz#37637 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37607_use_dense#37635 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37607_to_sparse#37636 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#37607_alt#37631, ##active#37607_to_sparse#37636, ##active#37607_use_dense#37635, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_e0b22e53d19d4581bea0f79e6210648d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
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
# arguments: #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_use_dense#37635 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37631 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#37607_alt#37631, ##active#37607_use_dense#37635, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_95f2dc932ae548c9bff5e535685dcb88(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37631 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#37607_alt#37631, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_59676d0703ce4eb9b7c4ba396b7243e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: ##active#37607_stored#37638 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37607_alt#37631 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_use_dense#37635 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#37607_alt#37631, ##active#37607_use_dense#37635, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_fc7e768f22a746508acd8d54c6933635(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 41
# arguments: ##active#37607_alt#37631 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_use_dense#37635 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#37607_alt#37631, ##active#37607_use_dense#37635, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_35b1be2db557483ea58813e375c7879b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: ##active#37607_use_dense#37635 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37607_alt#37631 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37634 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#37607_alt#37631, ##active#37607_in_dense#37634, ##active#37607_use_dense#37635, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_5b74c2b41d6646fbbb38c95746bf231e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 43
# arguments: #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37631 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37634 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#37607_alt#37631, ##active#37607_in_dense#37634, #D_bucket_prev#37568, #D_reached#37595, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_7df5d134cb1d45d1a981e8fc0c523882(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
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
# arguments: ##active#37607_alt#37631 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37634 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#37607_alt#37631, ##active#37607_in_dense#37634, #D_bucket_prev#37568, #D_reached#37595, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_a52b386a12ac45deb4b2423c2588e87a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37631 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37634 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#37592 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#37607_alt#37631, ##active#37607_in_dense#37634, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_0da656666b594b3bafa550dead3a8e15(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30,v31)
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
# arguments: ##active#37607_in_dense#37634 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_alt#37639 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#37607_in_alt#37639, #G_H#37576, #G_L#37573, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_143c948a9fe44a929de294146bfa42d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 47
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#37618 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#37619 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#37567_prev#37608, #D_bucket#37567, #G_H#37576, #G_L#37573, #bucket#37590, #delta#37565, #init_arg#37618, #init_arg#37619, #start#37566, D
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
    Finch.@finch_kernel function kernel_f22653d6b6b44629911a51723e5c5f0b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18,v19)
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
# arguments: #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#37598 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#37591 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37602 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#37614 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#37615 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#37567_prev#37608, #G_H#37576, #G_L#37573, #active#37609, #bucket#37590, #condition#37602, #delta#37565, #init_arg#37614, #init_arg#37615, #start#37566, D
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
    Finch.@finch_kernel function kernel_8210ad17ed5c4da9824f0652f7011736(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v19,v26,v27)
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
# arguments: #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37602 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#37650 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#37651 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#37567_prev#37608, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #condition#37602, #delta#37565, #init_arg#37650, #init_arg#37651, #start#37566, D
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
    Finch.@finch_kernel function kernel_00b81f57a7fa4deba210097a1941e3c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v3,v4,v5,v6,v7,v10,v11,v8,v9
    end
end)

# block kernel 50
# arguments: ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37602 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #condition#37602, #delta#37565, #start#37566, D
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
    Finch.@finch_kernel function kernel_c36dc4c3dd784ed98d1605d1b7a0fb4f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 51
# arguments: #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#37592 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_8015029175b14e93ac0f93140237c665(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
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
# arguments: #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#37592 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#37641 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#37642 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #init_arg#37641, #init_arg#37642, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_fc695f2085134852923207e6da7f4515(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v24,v33,v34,v35,v36)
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
# arguments: ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37643 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_in_dense#37643, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_fde428b374844a538dedeef9c7d1abde(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 54
# arguments: #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37643 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#37592 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_in_dense#37643, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_8e585f51b72a4043800d00a184315858(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v25,v26,v35,v36,v37,v38)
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
# arguments: #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_nnz#37646 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37607_use_dense#37644 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37607_to_sparse#37645 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_to_sparse#37645, ##active#37607_use_dense#37644, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_be581b51447a4ff39f12a2a807ef3cab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v34,v35)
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
# arguments: #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_use_dense#37644 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_use_dense#37644, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_131151ea2b7d4ca584f779c05e9fdfb0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_dcaad63def2f4646930e4063507852df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##active#37607_stored#37647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_use_dense#37644 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_use_dense#37644, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_0e291bd9ade44f72be0398d0b8c2ccc0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 59
# arguments: ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_use_dense#37644 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_use_dense#37644, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_c572788c9dad440daf087d2da4fa2768(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: ##active#37607_use_dense#37644 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37643 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_in_dense#37643, ##active#37607_use_dense#37644, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_e5b8dad60ce547e9a3fb58025744ed40(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 61
# arguments: #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37643 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_in_dense#37643, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket_prev#37568, #D_reached#37595, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_03126adb884943a495b251d170801acc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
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
# arguments: ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37643 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_in_dense#37643, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket_prev#37568, #D_reached#37595, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_4f710b21d4b648f4844da859a5d825e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37643 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#37592 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_in_dense#37643, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_fcb7bb512a9a4d18af5318cf9a26b4d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v37,v38)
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
# arguments: ##active#37607_in_dense#37643 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_alt#37648 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_in_alt#37648, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_645e50f89d28464faec11b6b07e3047d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 65
# arguments: ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #G_H#37576, #G_L#37573, #active#37607, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_e73be45a33094ddfabfecf99e1d997be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#37598 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#37591 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37602 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #condition#37602, #delta#37565, #start#37566, D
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
    Finch.@finch_kernel function kernel_6bd2d9925aec4a32b8ad841a367fdfd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v31,v32,v33,v34)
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
# arguments: #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#37592 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_282fe172c53e41779d2b570786bf1441(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v30,v31)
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
# arguments: #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#37592 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#37641 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#37642 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #init_arg#37641, #init_arg#37642, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_767c25de4d2346e4876b9b309c470cef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v24,v25,v36,v37,v38,v39)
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
# arguments: ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37643 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_in_dense#37643, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_d69b6befe2df4f2e90694c52acc98975(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= true
        return v0,v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 70
# arguments: #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37643 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#37592 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_in_dense#37643, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_4fde20ffa10648628e93a8e448a4607b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v26,v27,v38,v39,v40,v41)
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
# arguments: #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_nnz#37646 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37607_use_dense#37644 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37607_to_sparse#37645 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_to_sparse#37645, ##active#37607_use_dense#37644, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_6583843cafaa444baf7be3f5941d6287(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v37,v38)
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
# arguments: #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_use_dense#37644 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_use_dense#37644, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_6c6ba0a1a0af4ea1ab61bcb3bc4e9058(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_e1c6214883d24d2f853da7a6a38a0b82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: ##active#37607_stored#37647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_use_dense#37644 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_use_dense#37644, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_28ab2bbdd2214343903c2ace3b958dc1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 75
# arguments: ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_use_dense#37644 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_use_dense#37644, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_f4f1f83b9a254d16a4badf26bda3e2a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: ##active#37607_use_dense#37644 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37643 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_in_dense#37643, ##active#37607_use_dense#37644, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_77adeb61e3e54b37995371a024342bc9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 77
# arguments: #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37643 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_in_dense#37643, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket_prev#37568, #D_reached#37595, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_c5c5f98db92f40fdbcacfd11cbf3462c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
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
# arguments: ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37643 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_in_dense#37643, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket_prev#37568, #D_reached#37595, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_b3982f2ed509416db878106970ba0904(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#37595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#37568 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_dense#37643 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#37592 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37601 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_in_dense#37643, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #D_bucket_prev#37568, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #condition#37601, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_2276050724bb483e965b85d66c5f46ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v40,v41)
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
# arguments: ##active#37607_in_dense#37643 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37607_in_alt#37648 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37607_alt#37640, ##active#37607_in_alt#37648, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_90b60121e3f54c2cb8c93f9da88cc80d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 81
# arguments: ##active#37607_alt#37640 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #hi#37594, #lo#37593, #start#37566, D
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
    Finch.@finch_kernel function kernel_2fab6ce55e034628a5c5e07c1f96900f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#37593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#37594 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_bucket#37567, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #start#37566, D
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
    Finch.@finch_kernel function kernel_2347a1cb420e41aab4fea2d74181ecae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_nnz#37655 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37609_use_dense#37653 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37609_to_sparse#37654 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_to_sparse#37654, ##active#37609_use_dense#37653, #D_bucket#37567, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #start#37566, D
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
    Finch.@finch_kernel function kernel_743fcf2ed8384b93877d8801a74313f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v29)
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
# arguments: #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_use_dense#37653 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_use_dense#37653, #D_bucket#37567, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #start#37566, D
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
    Finch.@finch_kernel function kernel_097183169ebf41f6ab4aed0a37a5bcef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, #D_bucket#37567, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #start#37566, D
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
    Finch.@finch_kernel function kernel_065ae6ef5aa0451a80f4398041d1e9e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: ##active#37609_stored#37656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_use_dense#37653 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_use_dense#37653, #D_bucket#37567, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #start#37566, D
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
    Finch.@finch_kernel function kernel_a5036468e8e94393bdffce72cdd12912(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 87
# arguments: ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_use_dense#37653 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_use_dense#37653, #D_bucket#37567, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #start#37566, D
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
    Finch.@finch_kernel function kernel_2f07362549924abbb5a28378870b97d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: ##active#37609_use_dense#37653 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_in_dense#37652, ##active#37609_use_dense#37653, #D_bucket#37567, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #start#37566, D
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
    Finch.@finch_kernel function kernel_2e641353fef1465ca7fb91e674f2d3dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 89
# arguments: #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#37598 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_reached_heavy#37598, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #start#37566, D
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
    Finch.@finch_kernel function kernel_4c84306679e743eb8b97cbd24487942f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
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
# arguments: ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#37567 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#37598 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #D_reached_heavy#37598, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #delta#37565, #start#37566, D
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
    Finch.@finch_kernel function kernel_31bcbf66cf004aa5bbe134bcf27dc80d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#37598 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#37590 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#37566 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#37565 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#37567_prev#37608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_alt#37649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#37576 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#37573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37607 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37609 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#37591 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#37602 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#37567_prev#37608, ##active#37609_alt#37649, ##active#37609_in_dense#37652, #G_H#37576, #G_L#37573, #active#37607, #active#37609, #bucket#37590, #condition#37602, #delta#37565, #start#37566, D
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
    Finch.@finch_kernel function kernel_d7c576e639be491d92241066d9f25f5a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: ##active#37609_in_dense#37652 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37609_in_alt#37657 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#37609_in_alt#37657, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_80a33f77497f4905aa0084438f459442(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 93
# arguments: ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#37787 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#37611_alt#37658_stored#37699, ##active#37611_nnz#37664, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, #changed#37787, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, G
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
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_84fe8ef7ec99416787a585e18c584291(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v13,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 94
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#37620 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#37621 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###active#37611_alt#37658_stored#37699, ##active#37611_nnz#37664, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, #D_prev#37610, #init_arg#37620, #init_arg#37621, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_f53e9436be7a4eb7ba0d7d34987c1907(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= Inf
        for v22 = 1:v16
            for v23 = 1:v17
                v13[v23,v22] <<Finch.initwrite(Inf)>>= v0[v23,v22]
            end
        end
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v15 .= 0
        v15[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v3,v4,v5,v13,v14,v15,v6,v7,v8,v9,v10,v11,v0,v12
    end
end)

# block kernel 95
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#37659 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#37660 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###active#37611_alt#37658_stored#37699, ##active#37611_nnz#37664, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, #D_prev#37610, #init_arg#37659, #init_arg#37660, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = 1
        v19 = 1
        v21 = 1
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_ca72212ec16e4708b7c251fd9556d521(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v26,v27)
        v15 .= Inf
        for v28 = 1:v18
            for v29 = 1:v19
                if !isequal(v0[v29,v28],Inf)
                    for v30 = 1:v21
                        v15[v30,v28] <<min>>= (v0[v29,v28] + v1[v30,v29])
                    end
                end
            end
        end
        for v31 = 1:v26
            for v32 = 1:v27
                v0[v32,v31] <<min>>= v15[v32,v31]
            end
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= finch_size(v2,1)
        return v3,v4,v5,v6,v7,v8,v16,v17,v9,v10,v11,v12,v13,v14,v0,v1
    end
end)

# block kernel 96
# arguments: ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_in_dense#37661 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#37750 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#37611_alt#37658_stored#37699, ##active#37611_alt#37658, ##active#37611_in_dense#37661, ##active#37611_nnz#37664, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, #D_prev#37610, #changed#37750, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1949949f77f54acb98591f43ad46e872(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= true
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v15,v2,v3,v4,v5,v6,v16,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 97
# arguments: #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_in_dense#37661 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ###active#37611_alt#37658_stored#37699, ##active#37611_alt#37658, ##active#37611_in_dense#37661, ##active#37611_nnz#37664, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, #D_prev#37610, #active#37611, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = 1
        v19 = 1
        v23 = 1
        v26 = 1
        v27 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_0357cb61cfd446deb4b077c5ef36a345(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v23,v26,v27,v28,v29)
        v16 .= Inf
        for v30 = 1:v18
            for v31 = 1:v19
                v16[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31,v30],v1[v31,v30]),v1[v31,v30],Inf)
            end
        end
        for v32 = 1:v26
            for v33 = 1:v27
                if !isequal(v16[v33,v32],Inf)
                    v0[v33,v32] := v1[v33,v32]
                end
            end
        end
        v17 .= Inf
        for v34 = 1:v26
            for v35 = 1:v27
                if !isequal(v16[v35,v34],Inf)
                    for v36 = 1:v23
                        v17[v36,v34] <<min>>= (v16[v35,v34] + v2[v36,v35])
                    end
                end
            end
        end
        for v37 = 1:v28
            for v38 = 1:v29
                v1[v38,v37] <<min>>= v17[v38,v37]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v16,v10,v11,v12,v13,v14,v15,v1,v17,v2
    end
end)

# block kernel 98
# arguments: ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_in_dense#37661 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#37705 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#37611_alt#37658_stored#37699, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_in_dense#37661, ##active#37611_nnz#37664, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, #D_prev#37610, #G_T#37692, #G_stored#37694, #active#37611, #changed#37705, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_09c05bd524e34c50a2ea7b9336235f2b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v22,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 99
# arguments: ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_in_dense#37661 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#37611_alt#37658_stored#37699_prev#37706, ###active#37611_alt#37658_prev#37708, ###active#37611_alt#37658_stored#37699, ###active#37611_in_dense#37661_prev#37712, ###active#37611_nnz#37664_prev#37714, ###active#37611_stored#37665_prev#37716, ###active#37611_to_sparse#37663_prev#37718, ###active#37611_use_dense#37662_prev#37720, ##D_prev#37610_prev#37722, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_in_dense#37661, ##active#37611_nnz#37664, ##active#37611_prev#37726, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##push_pull_condition#37697_prev#37730, ##push_pull_condition#37704_prev#37732, ##push_pull_cost#37695_prev#37734, ##push_pull_cost#37696_prev#37736, ##push_pull_cost#37702_prev#37738, ##push_pull_cost#37703_prev#37740, #D_new_prev#37746, #D_prev#37610, #D_prev#37742, #G_T#37692, #G_stored#37694, #active#37611, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v39 = 1
        v40 = 1
        v41 = 1
        v42 = 1
        v43 = 1
        v44 = 1
        v45 = 1
        v46 = 1
        v47 = 1
        v48 = 1
    Finch.@finch_kernel function kernel_830b595db64b4973886b4232cfcc2955(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43,v44,v45,v46,v47,v48)
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= v0[]
        v23 .= Inf
        for v63 = 1:v39
            for v64 = 1:v40
                if !isequal(v1[v64,v63],Inf)
                    v23[v64,v63] <<Finch.initwrite(Inf)>>= v1[v64,v63]
                end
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
        for v65 = 1:v41
            for v66 = 1:v42
                v29[v66,v65] <<Finch.initwrite(Inf)>>= v7[v66,v65]
            end
        end
        v30 .= Inf
        for v67 = 1:v43
            for v68 = 1:v44
                v30[v68,v67] <<Finch.initwrite(Inf)>>= v8[v68,v67]
            end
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
        for v69 = 1:v45
            for v70 = 1:v46
                v37[v70,v69] <<Finch.initwrite(Inf)>>= v15[v70,v69]
            end
        end
        v38 .= Inf
        for v71 = 1:v47
            for v72 = 1:v48
                v38[v72,v71] <<Finch.initwrite(Inf)>>= v16[v72,v71]
            end
        end
        return v22,v23,v0,v24,v25,v26,v27,v28,v29,v17,v18,v1,v2,v3,v30,v4,v5,v31,v32,v33,v34,v35,v36,v38,v7,v37,v19,v20,v8,v9,v10,v11,v12,v13,v14,v15,v21
    end
end)

# block kernel 100
# arguments: #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#37611_alt#37658_stored#37699_prev#37706, ###active#37611_alt#37658_prev#37708, ###active#37611_alt#37658_stored#37699, ###active#37611_in_dense#37661_prev#37712, ###active#37611_nnz#37664_prev#37714, ###active#37611_stored#37665_prev#37716, ###active#37611_to_sparse#37663_prev#37718, ###active#37611_use_dense#37662_prev#37720, ##D_prev#37610_prev#37722, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_nnz#37664, ##active#37611_prev#37726, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, ##push_pull_condition#37697_prev#37730, ##push_pull_condition#37704_prev#37732, ##push_pull_cost#37695_prev#37734, ##push_pull_cost#37696_prev#37736, ##push_pull_cost#37702_prev#37738, ##push_pull_cost#37703_prev#37740, #D_new_prev#37746, #D_prev#37610, #D_prev#37742, #G_T#37692, #G_stored#37694, #active#37611, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v36 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v37 = 1
        v38 = 1
        v57 = 1
        v58 = 1
    Finch.@finch_kernel function kernel_7142e9756fa344148e512bd9ac2838de(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v57,v58)
        v33 .= Inf
        for v59 = 1:v37
            for v60 = 1:v38
                v33[v60,v59] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v60,v59],v1[v60,v59]),v1[v60,v59],Inf)
            end
        end
        v34 .= 0
        for v61 = 1:v57
            for v62 = 1:v58
                v34[] += !isequal(v33[v62,v61],Inf)
            end
        end
        v35 .= false
        v35[] <<Finch.initwrite(false)>>= (v34[] > (0.1 * (finch_size(v33,0) * finch_size(v33,1))))
        v36 .= false
        v36[] <<Finch.initwrite(false)>>= !(v35[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v34,v14,v15,v36,v35,v16,v17,v18,v19,v20,v21,v22,v0,v23,v24,v25,v33,v26,v27,v28,v29,v30,v31,v1,v32
    end
end)

# block kernel 101
# arguments: #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#37611_alt#37658_stored#37699_prev#37706, ###active#37611_alt#37658_prev#37708, ###active#37611_alt#37658_stored#37699, ###active#37611_in_dense#37661_prev#37712, ###active#37611_nnz#37664_prev#37714, ###active#37611_stored#37665_prev#37716, ###active#37611_to_sparse#37663_prev#37718, ###active#37611_use_dense#37662_prev#37720, ##D_prev#37610_prev#37722, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_nnz#37664, ##active#37611_prev#37726, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, ##push_pull_condition#37697_prev#37730, ##push_pull_condition#37704_prev#37732, ##push_pull_cost#37695_prev#37734, ##push_pull_cost#37696_prev#37736, ##push_pull_cost#37702_prev#37738, ##push_pull_cost#37703_prev#37740, #D_new_prev#37746, #D_prev#37610, #D_prev#37742, #G_T#37692, #G_stored#37694, #active#37611, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_2d34f509f1934f199b925782c8bf88d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38)
        v36 .= Inf
        for v59 = 1:v37
            for v60 = 1:v38
                if !isequal(v0[v60,v59],Inf)
                    v36[v60,v59] <<Finch.initwrite(Inf)>>= v0[v60,v59]
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v36,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v0,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 102
# arguments: #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#37611_alt#37658_stored#37699_prev#37706, ###active#37611_alt#37658_prev#37708, ###active#37611_alt#37658_stored#37699, ###active#37611_in_dense#37661_prev#37712, ###active#37611_nnz#37664_prev#37714, ###active#37611_stored#37665_prev#37716, ###active#37611_to_sparse#37663_prev#37718, ###active#37611_use_dense#37662_prev#37720, ##D_prev#37610_prev#37722, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_nnz#37664, ##active#37611_prev#37726, ##active#37611_to_sparse#37663, ##push_pull_condition#37697_prev#37730, ##push_pull_condition#37704_prev#37732, ##push_pull_cost#37695_prev#37734, ##push_pull_cost#37696_prev#37736, ##push_pull_cost#37702_prev#37738, ##push_pull_cost#37703_prev#37740, #D_new_prev#37746, #D_prev#37610, #D_prev#37742, #G_T#37692, #G_stored#37694, #active#37611, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_b8ef1a1876174e9ab387aa6240af4db6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36)
        v34 .= Inf
        for v57 = 1:v35
            for v58 = 1:v36
                if !isequal(ifelse(!isequal(v0[v58,v57],v1[v58,v57]),v1[v58,v57],Inf),Inf)
                    v34[v58,v57] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v58,v57],v1[v58,v57]),v1[v58,v57],Inf)
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v0,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v1,v33
    end
end)

# block kernel 103
# arguments: ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#37611_alt#37658_stored#37699_prev#37706, ###active#37611_alt#37658_prev#37708, ###active#37611_alt#37658_stored#37699, ###active#37611_in_dense#37661_prev#37712, ###active#37611_nnz#37664_prev#37714, ###active#37611_stored#37665_prev#37716, ###active#37611_to_sparse#37663_prev#37718, ###active#37611_use_dense#37662_prev#37720, ##D_prev#37610_prev#37722, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_nnz#37664, ##active#37611_prev#37726, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, ##push_pull_condition#37697_prev#37730, ##push_pull_condition#37704_prev#37732, ##push_pull_cost#37695_prev#37734, ##push_pull_cost#37696_prev#37736, ##push_pull_cost#37702_prev#37738, ##push_pull_cost#37703_prev#37740, #D_new_prev#37746, #D_prev#37610, #D_prev#37742, #G_T#37692, #G_stored#37694, #active#37611, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_63ccb3081fe947fa8733f8efe57f82f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36)
        v36 .= false
        v36[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v13,v14,v0,v15,v36,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 104
# arguments: ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#37611_alt#37658_stored#37699_prev#37706, ###active#37611_alt#37658_prev#37708, ###active#37611_alt#37658_stored#37699, ###active#37611_in_dense#37661_prev#37712, ###active#37611_nnz#37664_prev#37714, ###active#37611_stored#37665_prev#37716, ###active#37611_to_sparse#37663_prev#37718, ###active#37611_use_dense#37662_prev#37720, ##D_prev#37610_prev#37722, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_nnz#37664, ##active#37611_prev#37726, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, ##push_pull_condition#37697_prev#37730, ##push_pull_condition#37704_prev#37732, ##push_pull_cost#37695_prev#37734, ##push_pull_cost#37696_prev#37736, ##push_pull_cost#37702_prev#37738, ##push_pull_cost#37703_prev#37740, #D_new_prev#37746, #D_prev#37610, #D_prev#37742, #G_T#37692, #G_stored#37694, #active#37611, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_16b0a843307f4882b99b72d3a4e57183(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38)
        v36 .= Inf
        for v59 = 1:v37
            for v60 = 1:v38
                v36[v60,v59] <<Finch.initwrite(Inf)>>= v0[v60,v59]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v36,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 105
# arguments: ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_in_dense#37661 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#37611_alt#37658_stored#37699_prev#37706, ###active#37611_alt#37658_prev#37708, ###active#37611_alt#37658_stored#37699, ###active#37611_in_dense#37661_prev#37712, ###active#37611_nnz#37664_prev#37714, ###active#37611_stored#37665_prev#37716, ###active#37611_to_sparse#37663_prev#37718, ###active#37611_use_dense#37662_prev#37720, ##D_prev#37610_prev#37722, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_in_dense#37661, ##active#37611_nnz#37664, ##active#37611_prev#37726, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, ##push_pull_condition#37697_prev#37730, ##push_pull_condition#37704_prev#37732, ##push_pull_cost#37695_prev#37734, ##push_pull_cost#37696_prev#37736, ##push_pull_cost#37702_prev#37738, ##push_pull_cost#37703_prev#37740, #D_new_prev#37746, #D_prev#37610, #D_prev#37742, #G_T#37692, #G_stored#37694, #active#37611, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8844c5df35b143d4a7b0e037cdc4fe8b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v37 .= false
        v37[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v37,v13,v14,v15,v16,v0,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36
    end
end)

# block kernel 106
# arguments: #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_in_dense#37661 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#37611_alt#37658_stored#37699_prev#37706, ###active#37611_alt#37658_prev#37708, ###active#37611_alt#37658_stored#37699, ###active#37611_in_dense#37661_prev#37712, ###active#37611_nnz#37664_prev#37714, ###active#37611_stored#37665_prev#37716, ###active#37611_to_sparse#37663_prev#37718, ###active#37611_use_dense#37662_prev#37720, ##D_prev#37610_prev#37722, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_in_dense#37661, ##active#37611_nnz#37664, ##active#37611_prev#37726, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, ##push_pull_condition#37697_prev#37730, ##push_pull_condition#37704_prev#37732, ##push_pull_cost#37695_prev#37734, ##push_pull_cost#37696_prev#37736, ##push_pull_cost#37702_prev#37738, ##push_pull_cost#37703_prev#37740, #D_new_prev#37746, #D_prev#37610, #D_prev#37742, #G_T#37692, #G_stored#37694, #active#37611, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_3e545afd08ab41ab86ea33a74b160d1c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
        for v60 = 1:v38
            for v61 = 1:v39
                if !isequal(v0[v61,v60],Inf)
                    v2[v61,v60] := v1[v61,v60]
                end
            end
        end
        v35 .= 0.0
        v35[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v3,0),1)) * max(min(finch_size(v0,1),v4[]),1))
        v36 .= 0.0
        v36[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v5,0)),1)) * max(v6[],1))
        v37 .= false
        v37[] <<Finch.initwrite(false)>>= (v35[] <= v36[])
        return v7,v8,v9,v10,v11,v12,v13,v14,v15,v4,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v2,v31,v3,v6,v0,v37,v32,v35,v36,v33,v34,v1,v5
    end
end)

# block kernel 107
# arguments: #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_in_dense#37661 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#43756 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ####active#37611_alt#37658_stored#37699_prev#37706, ###active#37611_alt#37658_prev#37708, ###active#37611_alt#37658_stored#37699, ###active#37611_in_dense#37661_prev#37712, ###active#37611_nnz#37664_prev#37714, ###active#37611_stored#37665_prev#37716, ###active#37611_to_sparse#37663_prev#37718, ###active#37611_use_dense#37662_prev#37720, ##D_prev#37610_prev#37722, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_in_dense#37661, ##active#37611_nnz#37664, ##active#37611_prev#37726, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, ##push_pull_condition#37697_prev#37730, ##push_pull_condition#37704_prev#37732, ##push_pull_cost#37695_prev#37734, ##push_pull_cost#37696_prev#37736, ##push_pull_cost#37702_prev#37738, ##push_pull_cost#37703_prev#37740, #D_new_prev#37746, #D_prev#37610, #D_prev#37742, #G_T#37692, #G_stored#37694, #active#37611, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v39 = Finch.ShortCircuitScalar{Inf, Float64}()
        v40 = 1
        v41 = 1
        v42 = 1
    Finch.@finch_kernel function kernel_4911b8d40f004239843d13a535324857(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42)
        v38 .= Inf
        for v64 = 1:v40
            for v65 = 1:v42
                v39 .= Inf
                for v66 = 1:v41
                    v39[] <<min>>= (v0[v66,v64] + v1[v66,v65])
                end
                v38[v65,v64] <<min>>= v39[]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v1,v29,v0,v30,v31,v32,v33,v34,v35,v36,v38,v37
    end
end)

# block kernel 108
# arguments: #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_in_dense#37661 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#37611_alt#37658_stored#37699_prev#37706, ###active#37611_alt#37658_prev#37708, ###active#37611_alt#37658_stored#37699, ###active#37611_in_dense#37661_prev#37712, ###active#37611_nnz#37664_prev#37714, ###active#37611_stored#37665_prev#37716, ###active#37611_to_sparse#37663_prev#37718, ###active#37611_use_dense#37662_prev#37720, ##D_prev#37610_prev#37722, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_in_dense#37661, ##active#37611_nnz#37664, ##active#37611_prev#37726, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, ##push_pull_condition#37697_prev#37730, ##push_pull_condition#37704_prev#37732, ##push_pull_cost#37695_prev#37734, ##push_pull_cost#37696_prev#37736, ##push_pull_cost#37702_prev#37738, ##push_pull_cost#37703_prev#37740, #D_new_prev#37746, #D_prev#37610, #D_prev#37742, #G_T#37692, #G_stored#37694, #active#37611, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v39 = 1
        v40 = 1
        v42 = 1
    Finch.@finch_kernel function kernel_e8dfd445c9a645b3b6621e10563cd2fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v42)
        v38 .= Inf
        for v63 = 1:v39
            for v64 = 1:v40
                if !isequal(v0[v64,v63],Inf)
                    for v65 = 1:v42
                        v38[v65,v63] <<min>>= (v0[v64,v63] + v1[v65,v64])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v0,v31,v32,v33,v34,v35,v36,v37,v38,v1
    end
end)

# block kernel 109
# arguments: ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_in_dense#37661 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#37611_alt#37658_stored#37699_prev#37706, ###active#37611_alt#37658_prev#37708, ###active#37611_in_dense#37661_prev#37712, ###active#37611_nnz#37664_prev#37714, ###active#37611_stored#37665_prev#37716, ###active#37611_to_sparse#37663_prev#37718, ###active#37611_use_dense#37662_prev#37720, ##D_prev#37610_prev#37722, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_in_dense#37661, ##active#37611_nnz#37664, ##active#37611_prev#37726, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, ##push_pull_condition#37697_prev#37730, ##push_pull_condition#37704_prev#37732, ##push_pull_cost#37695_prev#37734, ##push_pull_cost#37696_prev#37736, ##push_pull_cost#37702_prev#37738, ##push_pull_cost#37703_prev#37740, #D_new_prev#37746, #D_prev#37610, #D_prev#37742, #G_T#37692, #G_stored#37694, #active#37611, #push_pull_condition#37697, #push_pull_cost#37695, #push_pull_cost#37696, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_7573c24b89df444eb33f2347204e731c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        for v56 = 1:v34
            for v57 = 1:v35
                if !isequal(v0[v57,v56],Inf)
                    v2[v57,v56] := v1[v57,v56]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v2,v26,v27,v28,v29,v30,v31,v32,v1,v33
    end
end)

# block kernel 110
# arguments: ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_in_dense#37661 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#37611_alt#37658_stored#37699_prev#37706, ###active#37611_alt#37658_prev#37708, ###active#37611_alt#37658_stored#37699, ###active#37611_in_dense#37661_prev#37712, ###active#37611_nnz#37664_prev#37714, ###active#37611_stored#37665_prev#37716, ###active#37611_to_sparse#37663_prev#37718, ###active#37611_use_dense#37662_prev#37720, ##D_prev#37610_prev#37722, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_in_dense#37661, ##active#37611_nnz#37664, ##active#37611_prev#37726, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, ##push_pull_condition#37697_prev#37730, ##push_pull_condition#37704_prev#37732, ##push_pull_cost#37695_prev#37734, ##push_pull_cost#37696_prev#37736, ##push_pull_cost#37702_prev#37738, ##push_pull_cost#37703_prev#37740, #D_new_prev#37746, #D_prev#37610, #D_prev#37742, #G_T#37692, #G_stored#37694, #active#37611, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ca785cc2f2f4416495b499b5fd6d5bc8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v35 .= 0.0
        v35[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v36 .= 0.0
        v36[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v37 .= false
        v37[] <<Finch.initwrite(false)>>= (v35[] <= v36[])
        return v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v3,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v1,v5,v30,v31,v37,v32,v33,v35,v36,v34,v4
    end
end)

# block kernel 111
# arguments: ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_in_dense#37661 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#44067 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ####active#37611_alt#37658_stored#37699_prev#37706, ###active#37611_alt#37658_prev#37708, ###active#37611_alt#37658_stored#37699, ###active#37611_in_dense#37661_prev#37712, ###active#37611_nnz#37664_prev#37714, ###active#37611_stored#37665_prev#37716, ###active#37611_to_sparse#37663_prev#37718, ###active#37611_use_dense#37662_prev#37720, ##D_prev#37610_prev#37722, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_in_dense#37661, ##active#37611_nnz#37664, ##active#37611_prev#37726, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, ##push_pull_condition#37697_prev#37730, ##push_pull_condition#37704_prev#37732, ##push_pull_cost#37695_prev#37734, ##push_pull_cost#37696_prev#37736, ##push_pull_cost#37702_prev#37738, ##push_pull_cost#37703_prev#37740, #D_new_prev#37746, #D_prev#37610, #D_prev#37742, #G_T#37692, #G_stored#37694, #active#37611, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v39 = Finch.ShortCircuitScalar{Inf, Float64}()
        v40 = 1
        v41 = 1
        v42 = 1
    Finch.@finch_kernel function kernel_c7e709fd32cb4e1d9000e6035c1a4c80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42)
        v38 .= Inf
        for v64 = 1:v40
            for v65 = 1:v42
                v39 .= Inf
                for v66 = 1:v41
                    v39[] <<min>>= (v0[Finch.follow(v66),v64] + v1[v66,v65])
                end
                v38[v65,v64] <<min>>= v39[]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v1,v28,v29,v30,v31,v32,v33,v34,v35,v36,v38,v37
    end
end)

# block kernel 112
# arguments: ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_in_dense#37661 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#37611_alt#37658_stored#37699_prev#37706, ###active#37611_alt#37658_prev#37708, ###active#37611_alt#37658_stored#37699, ###active#37611_in_dense#37661_prev#37712, ###active#37611_nnz#37664_prev#37714, ###active#37611_stored#37665_prev#37716, ###active#37611_to_sparse#37663_prev#37718, ###active#37611_use_dense#37662_prev#37720, ##D_prev#37610_prev#37722, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_in_dense#37661, ##active#37611_nnz#37664, ##active#37611_prev#37726, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, ##push_pull_condition#37697_prev#37730, ##push_pull_condition#37704_prev#37732, ##push_pull_cost#37695_prev#37734, ##push_pull_cost#37696_prev#37736, ##push_pull_cost#37702_prev#37738, ##push_pull_cost#37703_prev#37740, #D_new_prev#37746, #D_prev#37610, #D_prev#37742, #G_T#37692, #G_stored#37694, #active#37611, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v39 = 1
        v40 = 1
        v42 = 1
    Finch.@finch_kernel function kernel_959bf527fed2475a9bc4d4268c7f923f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v42)
        v38 .= Inf
        for v63 = 1:v39
            for v64 = 1:v40
                if !isequal(v0[v64,v63],Inf)
                    for v65 = 1:v42
                        v38[v65,v63] <<min>>= (v0[v64,v63] + v1[v65,v64])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v1
    end
end)

# block kernel 113
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_stored#37699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ####active#37611_alt#37658_stored#37699_prev#37706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_alt#37658 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#37611_alt#37658_prev#37708 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_in_dense#37661 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_in_dense#37661_prev#37712 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_nnz#37664 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#37611_nnz#37664_prev#37714 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#37611_stored#37665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#37611_stored#37665_prev#37716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#37611_to_sparse#37663 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_to_sparse#37663_prev#37718 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_use_dense#37662 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_prev#37720 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#37610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#37610_prev#37722 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#37611 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_prev#37726 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#37697 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37697_prev#37730 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#37704 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_prev#37732 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#37695 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37695_prev#37734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37696 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37696_prev#37736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37702_prev#37738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#37703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#37703_prev#37740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#37742 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#37746 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#37692_stored#37693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#37698_stored#37700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#37692 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#37694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#37611_alt#37658_stored#37699_changed#37707 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_alt#37658_changed#37711 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_in_dense#37661_changed#37713 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_nnz#37664_changed#37715 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_stored#37665_changed#37717 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_to_sparse#37663_changed#37719 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#37611_use_dense#37662_changed#37721 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#37610_changed#37725 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#37611_changed#37729 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37697_changed#37731 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#37704_changed#37733 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37695_changed#37735 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37696_changed#37737 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37702_changed#37739 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#37703_changed#37741 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#37745 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#37749 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#37705 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#37611_alt#37658_stored#37699, ##G_T#37692_stored#37693, ##G_T#37698_stored#37700, ##active#37611_alt#37658, ##active#37611_in_dense#37661, ##active#37611_nnz#37664, ##active#37611_stored#37665, ##active#37611_to_sparse#37663, ##active#37611_use_dense#37662, #D_prev#37610, #G_T#37692, #G_stored#37694, #active#37611, #changed#37705, #push_pull_condition#37697, #push_pull_condition#37704, #push_pull_cost#37695, #push_pull_cost#37696, #push_pull_cost#37702, #push_pull_cost#37703, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v60 = 1
        v61 = 1
        v62 = 1
        v65 = 1
        v66 = 1
        v69 = 1
        v70 = 1
    Finch.@finch_kernel function kernel_ccaa08502f894d4684e5b452626f95b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43,v44,v45,v46,v47,v48,v49,v50,v51,v52,v53,v54,v55,v56,v57,v58,v59,v60,v61,v62,v65,v66,v69,v70)
        for v81 = 1:v59
            for v82 = 1:v60
                v0[v82,v81] <<min>>= v1[v82,v81]
            end
        end
        v39 .= false
        v39[] <<Finch.initwrite(false)>>= !isequal(v2[],v3[])
        v40 .= false
        for v83 = 1:v61
            for v84 = 1:v62
                v40[] |= !isequal(v4[v84,v83],v5[v84,v83])
            end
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
        for v85 = 1:v65
            for v86 = 1:v66
                v46[] |= !isequal(v16[v86,v85],v17[v86,v85])
            end
        end
        v47 .= false
        for v87 = 1:v69
            for v88 = 1:v70
                v47[] |= !isequal(v18[v88,v87],v19[v88,v87])
            end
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
        for v89 = 1:v57
            for v90 = 1:v58
                v54[] |= !isequal(v0[v90,v89],v32[v90,v89])
            end
        end
        v55 .= false
        for v91 = 1:v59
            for v92 = 1:v60
                v55[] |= !isequal(v1[v92,v91],v33[v92,v91])
            end
        end
        v56 .= false
        v56[] <<Finch.initwrite(false)>>= Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(v39[],v40[]),v41[]),v42[]),v43[]),v44[]),v45[]),v46[]),v47[]),v48[]),v49[]),v50[]),v51[]),v52[]),v53[]),v54[]),v55[])
        return v2,v34,v35,v4,v6,v8,v10,v12,v14,v16,v36,v37,v18,v56,v20,v22,v24,v26,v28,v30,v0,v1,v38
    end
end)

# block kernel 114
# arguments: ##active#37611_in_dense#37661 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#37611_in_alt#37666 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#37611_in_alt#37666, D
# reuses kernel_80a33f77497f4905aa0084438f459442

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
    local D, _ok_37604, _condition_37605, ___active_37611_alt_37658_stored_37699, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, _delta_37565, _start_37566, _init_arg_37569, _init_arg_37570, _D_bucket_37567, _ok_37579, _condition_37603, _bucket_37580, _remaining_37581, _condition_37589, _init_arg_37612, _init_arg_37613, _active_37606, _G_T_37667, _G_stored_37669, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _lo_37583, _hi_37584, _count_37582, _condition_37588, _D_bucket_prev_37568, _push_pull_cost_37670, _push_pull_cost_37671, _push_pull_condition_37672, _D_reached_37585, _short_circuit_38132, _init_arg_37623, _init_arg_37624, __active_37606_alt_37622, __active_37606_in_dense_37625, _push_pull_cost_37676, _push_pull_cost_37677, _push_pull_condition_37678, _short_circuit_38451, __active_37606_nnz_37628, __active_37606_use_dense_37626, __active_37606_to_sparse_37627, __active_37606_stored_37629, _push_pull_cost_37682, _push_pull_cost_37683, _push_pull_condition_37684, _short_circuit_39114, ___active_37606_alt_37622_stored_37686, _push_pull_cost_37689, _push_pull_cost_37690, _push_pull_condition_37691, _short_circuit_39277, __active_37606_in_alt_37630, _G_L_37573, _G_H_37576, _bucket_37590, _remaining_37591, _condition_37602, _lo_37593, _hi_37594, _count_37592, _condition_37601, _init_arg_37616, _init_arg_37617, _active_37607, _D_reached_37595, _init_arg_37632, _init_arg_37633, __active_37607_alt_37631, __active_37607_in_dense_37634, __active_37607_nnz_37637, __active_37607_use_dense_37635, __active_37607_to_sparse_37636, __active_37607_stored_37638, __active_37607_in_alt_37639, __D_bucket_37567_prev_37608, _init_arg_37618, _init_arg_37619, _active_37609, _D_reached_heavy_37598, _init_arg_37614, _init_arg_37615, _init_arg_37650, _init_arg_37651, __active_37609_alt_37649, __active_37609_in_dense_37652, _init_arg_37641, _init_arg_37642, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37607_nnz_37646, __active_37607_use_dense_37644, __active_37607_to_sparse_37645, __active_37607_stored_37647, __active_37607_in_alt_37648, __active_37609_nnz_37655, __active_37609_use_dense_37653, __active_37609_to_sparse_37654, __active_37609_stored_37656, __active_37609_in_alt_37657, _changed_37787, _D_prev_37610, _init_arg_37620, _init_arg_37621, _active_37611, D_new, _init_arg_37659, _init_arg_37660, __active_37611_alt_37658, __active_37611_in_dense_37661, _changed_37750, _G_T_37692, _G_stored_37694, __G_T_37692_stored_37693, __G_T_37698_stored_37700, _changed_37705, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __active_37611_prev_37726, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_prev_37742, _D_new_prev_37746, _short_circuit_43756, _short_circuit_44067, ____active_37611_alt_37658_stored_37699_changed_37707, ___active_37611_alt_37658_changed_37711, ___active_37611_in_dense_37661_changed_37713, ___active_37611_nnz_37664_changed_37715, ___active_37611_stored_37665_changed_37717, ___active_37611_to_sparse_37663_changed_37719, ___active_37611_use_dense_37662_changed_37721, __D_prev_37610_changed_37725, __active_37611_changed_37729, __push_pull_condition_37697_changed_37731, __push_pull_condition_37704_changed_37733, __push_pull_cost_37695_changed_37735, __push_pull_cost_37696_changed_37737, __push_pull_cost_37702_changed_37739, __push_pull_cost_37703_changed_37741, _D_changed_37745, _D_new_changed_37749, __active_37611_in_alt_37666
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_37604 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_37605 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (___active_37611_alt_37658_stored_37699, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _condition_37605, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, ) = kernel_91f2be7690dd40e7a84c4c0570d1f618(S, G, ___active_37611_alt_37658_stored_37699, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, _ok_37604, _condition_37605, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_37604 = glam_release!(_ok_37604, glam_args)
    if _condition_37605[]
        _condition_37605 = glam_release!(_condition_37605, glam_args)
        _delta_37565 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_37566 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_37569 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _init_arg_37570 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        (_delta_37565, _init_arg_37569, _init_arg_37570, _start_37566, D, G, ) = kernel_bd050576b6ee4bc49330376f95ec8dc9(D, G, _delta_37565, _start_37566, _init_arg_37569, _init_arg_37570, finch_size(D, 0), finch_size(D, 1))
        _D_bucket_37567 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_37569[]) * Int(_init_arg_37570[]))), Int(_init_arg_37570[])), Int(_init_arg_37569[])))
        _init_arg_37569 = glam_release!(_init_arg_37569, glam_args)
        _init_arg_37570 = glam_release!(_init_arg_37570, glam_args)
        _ok_37579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_37603 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_37567, _condition_37603, _delta_37565, _start_37566, D, G, ) = kernel_c9a80110572c48b8a996b2d6ac9a8f0b(G, _delta_37565, _D_bucket_37567, _start_37566, D, _ok_37579, _condition_37603, finch_size(G, 0), finch_size(G, 1))
        _ok_37579 = glam_release!(_ok_37579, glam_args)
        if _condition_37603[]
            _condition_37603 = glam_release!(_condition_37603, glam_args)
            _bucket_37580 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_37581 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_37589 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_37612 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_37613 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_bucket_37580, _condition_37589, _delta_37565, _init_arg_37612, _init_arg_37613, _start_37566, D, G, ) = kernel_e0fd646ef84a4231b859812c6d2472c3(_D_bucket_37567, _delta_37565, _start_37566, D, G, _bucket_37580, _remaining_37581, _condition_37589, _init_arg_37612, _init_arg_37613)
            _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
            _remaining_37581 = glam_release!(_remaining_37581, glam_args)
            _active_37606 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_37612[]) * Int(_init_arg_37613[]))), Int(_init_arg_37613[])), Int(_init_arg_37612[])))
            _init_arg_37612 = glam_release!(_init_arg_37612, glam_args)
            _init_arg_37613 = glam_release!(_init_arg_37613, glam_args)
            _G_T_37667 = glam_transpose(G, (1, 0,))
            _G_stored_37669 = glam_dimension_size(G, 1)
            __G_T_37667_stored_37668 = glam_dimension_size(_G_T_37667, 1)
            __G_T_37673_stored_37674 = glam_dimension_size(_G_T_37667, 1)
            __G_T_37679_stored_37680 = glam_dimension_size(_G_T_37667, 1)
            __G_T_37685_stored_37687 = glam_dimension_size(_G_T_37667, 1)
            while _condition_37589[]
                _condition_37589 = glam_release!(_condition_37589, glam_args)
                _lo_37583 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_37584 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_37567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_37582 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_37588 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _D_bucket_37567, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _condition_37588, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_40eb6360f43a4f30ad72a323774ba004(_start_37566, _bucket_37580, _delta_37565, D, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _G_T_37667, _G_stored_37669, _active_37606, G, _lo_37583, _hi_37584, _D_bucket_37567, _count_37582, _condition_37588, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1))
                _count_37582 = glam_release!(_count_37582, glam_args)
                while _condition_37588[]
                    _condition_37588 = glam_release!(_condition_37588, glam_args)
                    _D_bucket_prev_37568 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), ))
                    _push_pull_cost_37670 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_37671 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_37672 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _push_pull_condition_37672, _start_37566, D, G, ) = kernel_d76ba5b18d3b4333a72a34081cfca418(_D_bucket_37567, _G_T_37667, __G_T_37667_stored_37668, G, _G_stored_37669, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, _D_bucket_prev_37568, _push_pull_cost_37670, _push_pull_cost_37671, _push_pull_condition_37672, finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1))
                    _push_pull_cost_37670 = glam_release!(_push_pull_cost_37670, glam_args)
                    _push_pull_cost_37671 = glam_release!(_push_pull_cost_37671, glam_args)
                    if _push_pull_condition_37672[]
                        _push_pull_condition_37672 = glam_release!(_push_pull_condition_37672, glam_args)
                        _D_reached_37585 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_37567, 0), finch_size(_G_T_37667, 0), ))
                        _short_circuit_38132 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _D_bucket_prev_37568, _D_reached_37585, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_e9ce896f6e8d49c2908b0a348b98987b(_D_bucket_37567, _G_T_37667, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _D_bucket_prev_37568, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, _D_reached_37585, _short_circuit_38132, finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), finch_size(_G_T_37667, 0))
                        _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                        _short_circuit_38132 = glam_release!(_short_circuit_38132, glam_args)
                    else
                        _push_pull_condition_37672 = glam_release!(_push_pull_condition_37672, glam_args)
                        _D_reached_37585 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_37567, 0), finch_size(G, 1), ))
                        (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _D_bucket_prev_37568, _D_reached_37585, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_532014372ecb47c2b349b73dc191c1fc(_D_bucket_37567, G, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, _D_reached_37585, finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), finch_size(G, 1))
                        _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                    end
                    _D_bucket_37567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_37582 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_37588 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_37623 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_37624 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _condition_37588, _delta_37565, _hi_37584, _init_arg_37623, _init_arg_37624, _lo_37583, _start_37566, D, G, ) = kernel_aeff334eb29e4815876032d6a24b5fa6(D, _D_reached_37585, _lo_37583, _hi_37584, _D_bucket_prev_37568, _active_37606, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _G_T_37667, _G_stored_37669, _bucket_37580, _delta_37565, _start_37566, G, _D_bucket_37567, _count_37582, _condition_37588, _init_arg_37623, _init_arg_37624, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_37585, 0), finch_size(_D_reached_37585, 1), finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1))
                    _D_reached_37585 = glam_release!(_D_reached_37585, glam_args)
                    _count_37582 = glam_release!(_count_37582, glam_args)
                    __active_37606_alt_37622 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_37623[]) * Int(_init_arg_37624[]))), Int(_init_arg_37624[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_37623[]) + 1)), zeros(Bool, Int(_init_arg_37623[]) * Int(_init_arg_37624[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_37623[])))
                    _init_arg_37623 = glam_release!(_init_arg_37623, glam_args)
                    _init_arg_37624 = glam_release!(_init_arg_37624, glam_args)
                    __active_37606_in_dense_37625 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _condition_37588, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_747f1716f0b7483bb7f3ea8c7bf2987d(__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _condition_37588, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, __active_37606_in_dense_37625)
                    while _condition_37588[]
                        _condition_37588 = glam_release!(_condition_37588, glam_args)
                        _active_37606 = glam_release!(_active_37606, glam_args)
                        _active_37606 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                        _push_pull_cost_37676 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_37677 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_37678 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _push_pull_condition_37678, _start_37566, D, G, ) = kernel_e7162a3da85e435db055ab0f67fbb1e4(_D_bucket_prev_37568, _D_bucket_37567, _G_T_37667, __G_T_37673_stored_37674, G, _G_stored_37669, __G_T_37667_stored_37668, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, _active_37606, _push_pull_cost_37676, _push_pull_cost_37677, _push_pull_condition_37678, finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), finch_size(_active_37606, 0), finch_size(_active_37606, 1))
                        _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                        _push_pull_cost_37676 = glam_release!(_push_pull_cost_37676, glam_args)
                        _push_pull_cost_37677 = glam_release!(_push_pull_cost_37677, glam_args)
                        if _push_pull_condition_37678[]
                            _push_pull_condition_37678 = glam_release!(_push_pull_condition_37678, glam_args)
                            _D_reached_37585 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_37606, 0), finch_size(_G_T_37667, 0), ))
                            _short_circuit_38451 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_prev_37568, _D_reached_37585, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_d3f49b249a18454987ce535a46ea6018(_active_37606, _G_T_37667, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_prev_37568, _G_stored_37669, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, _D_reached_37585, _short_circuit_38451, finch_size(_active_37606, 0), finch_size(_active_37606, 1), finch_size(_G_T_37667, 0))
                            _short_circuit_38451 = glam_release!(_short_circuit_38451, glam_args)
                        else
                            _push_pull_condition_37678 = glam_release!(_push_pull_condition_37678, glam_args)
                            _D_reached_37585 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_37606, 0), finch_size(G, 1), ))
                            (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_prev_37568, _D_reached_37585, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_6bf6e9ee6c364df3a3352fa9f70cc024(_active_37606, G, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, _D_reached_37585, finch_size(_active_37606, 0), finch_size(_active_37606, 1), finch_size(G, 1))
                        end
                        _D_bucket_37567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _count_37582 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_37588 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _condition_37588, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_acc5eb1ccf5e498c927ca95661945119(D, _D_reached_37585, _lo_37583, _hi_37584, _D_bucket_prev_37568, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _start_37566, G, _D_bucket_37567, _count_37582, _condition_37588, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_37585, 0), finch_size(_D_reached_37585, 1), finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1))
                        _D_reached_37585 = glam_release!(_D_reached_37585, glam_args)
                        _count_37582 = glam_release!(_count_37582, glam_args)
                        while _condition_37588[]
                            _condition_37588 = glam_release!(_condition_37588, glam_args)
                            if __active_37606_in_dense_37625[]
                                __active_37606_in_dense_37625 = glam_release!(__active_37606_in_dense_37625, glam_args)
                                _active_37606 = glam_release!(_active_37606, glam_args)
                                _active_37606 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                                __active_37606_nnz_37628 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_37606_use_dense_37626 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_37606_to_sparse_37627 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_to_sparse_37627, __active_37606_use_dense_37626, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_a1653095e8b8479980baa12675f3d218(_D_bucket_prev_37568, _D_bucket_37567, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, _G_T_37667, _G_stored_37669, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, _active_37606, __active_37606_nnz_37628, __active_37606_use_dense_37626, __active_37606_to_sparse_37627, finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), finch_size(_active_37606, 0), finch_size(_active_37606, 1))
                                __active_37606_nnz_37628 = glam_release!(__active_37606_nnz_37628, glam_args)
                                if __active_37606_to_sparse_37627[]
                                    __active_37606_to_sparse_37627 = glam_release!(__active_37606_to_sparse_37627, glam_args)
                                    __active_37606_alt_37622 = glam_release!(__active_37606_alt_37622, glam_args)
                                    __active_37606_alt_37622 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_37606, 0), finch_size(_active_37606, 1), ))
                                    (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_use_dense_37626, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_881d0271a8194d37830bfdf319408f3c(_active_37606, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_use_dense_37626, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, __active_37606_alt_37622, finch_size(_active_37606, 0), finch_size(_active_37606, 1))
                                else
                                    __active_37606_to_sparse_37627 = glam_release!(__active_37606_to_sparse_37627, glam_args)
                                end
                            else
                                __active_37606_in_dense_37625 = glam_release!(__active_37606_in_dense_37625, glam_args)
                                __active_37606_alt_37622 = glam_release!(__active_37606_alt_37622, glam_args)
                                __active_37606_alt_37622 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                                (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_3f248091d7d641fdb6054a5b8d48db67(_D_bucket_prev_37568, _D_bucket_37567, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, __active_37606_alt_37622, finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1))
                                __active_37606_stored_37629 = glam_dimension_size(__active_37606_alt_37622, 1)
                                __active_37606_use_dense_37626 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_use_dense_37626, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_49c4bf6328ed47d2b31e87ad19608afa(__active_37606_stored_37629, __active_37606_alt_37622, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, __active_37606_use_dense_37626)
                                __active_37606_stored_37629 = glam_release!(__active_37606_stored_37629, glam_args)
                                if __active_37606_use_dense_37626[]
                                    _active_37606 = glam_release!(_active_37606, glam_args)
                                    _active_37606 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_37606_alt_37622, 0), finch_size(__active_37606_alt_37622, 1), ))
                                    (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_use_dense_37626, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_aef6edb49710451e8f82af2d1733594d(__active_37606_alt_37622, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_use_dense_37626, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, _active_37606, finch_size(__active_37606_alt_37622, 0), finch_size(__active_37606_alt_37622, 1))
                                end
                            end
                            __active_37606_in_dense_37625 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, __active_37606_use_dense_37626, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_60a9415f1da043a086b93aab44211699(__active_37606_use_dense_37626, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, __active_37606_in_dense_37625)
                            if __active_37606_use_dense_37626[]
                                __active_37606_use_dense_37626 = glam_release!(__active_37606_use_dense_37626, glam_args)
                                _push_pull_cost_37682 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_cost_37683 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_condition_37684 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _push_pull_condition_37684, _start_37566, D, G, ) = kernel_26920cb5574c4073b36c3da334aa8be7(_active_37606, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, __G_T_37679_stored_37680, G, _G_stored_37669, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, _push_pull_cost_37682, _push_pull_cost_37683, _push_pull_condition_37684, finch_size(_active_37606, 0), finch_size(_active_37606, 1))
                                _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                                _push_pull_cost_37682 = glam_release!(_push_pull_cost_37682, glam_args)
                                _push_pull_cost_37683 = glam_release!(_push_pull_cost_37683, glam_args)
                                if _push_pull_condition_37684[]
                                    _push_pull_condition_37684 = glam_release!(_push_pull_condition_37684, glam_args)
                                    _D_reached_37585 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_37606, 0), finch_size(_G_T_37667, 0), ))
                                    _short_circuit_39114 = Finch.ShortCircuitScalar{Inf, Float64}()
                                    (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_prev_37568, _D_reached_37585, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_d3f49b249a18454987ce535a46ea6018(_active_37606, _G_T_37667, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_prev_37568, _G_stored_37669, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, _D_reached_37585, _short_circuit_39114, finch_size(_active_37606, 0), finch_size(_active_37606, 1), finch_size(_G_T_37667, 0))
                                    _short_circuit_39114 = glam_release!(_short_circuit_39114, glam_args)
                                else
                                    _push_pull_condition_37684 = glam_release!(_push_pull_condition_37684, glam_args)
                                    _D_reached_37585 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_37606, 0), finch_size(G, 1), ))
                                    (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_prev_37568, _D_reached_37585, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_6bf6e9ee6c364df3a3352fa9f70cc024(_active_37606, G, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, _D_reached_37585, finch_size(_active_37606, 0), finch_size(_active_37606, 1), finch_size(G, 1))
                                end
                            else
                                __active_37606_use_dense_37626 = glam_release!(__active_37606_use_dense_37626, glam_args)
                                (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_a6817f1bbdfc4b7cab86817359e3ca63(__active_37606_alt_37622, _D_bucket_37567, _D_bucket_prev_37568, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_in_dense_37625, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, finch_size(__active_37606_alt_37622, 0), finch_size(__active_37606_alt_37622, 1))
                                _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                                ___active_37606_alt_37622_stored_37686 = glam_dimension_size(__active_37606_alt_37622, 1)
                                _push_pull_cost_37689 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_cost_37690 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_condition_37691 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _push_pull_condition_37691, _start_37566, D, G, ) = kernel_94746876873343c19d12884b7af5bf12(__active_37606_alt_37622, _G_T_37667, ___active_37606_alt_37622_stored_37686, __G_T_37685_stored_37687, G, _G_stored_37669, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __active_37606_in_dense_37625, _D_bucket_prev_37568, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, _push_pull_cost_37689, _push_pull_cost_37690, _push_pull_condition_37691)
                                ___active_37606_alt_37622_stored_37686 = glam_release!(___active_37606_alt_37622_stored_37686, glam_args)
                                _push_pull_cost_37689 = glam_release!(_push_pull_cost_37689, glam_args)
                                _push_pull_cost_37690 = glam_release!(_push_pull_cost_37690, glam_args)
                                if _push_pull_condition_37691[]
                                    _push_pull_condition_37691 = glam_release!(_push_pull_condition_37691, glam_args)
                                    _D_reached_37585 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_37606_alt_37622, 0), finch_size(_G_T_37667, 0), ))
                                    _short_circuit_39277 = Finch.ShortCircuitScalar{Inf, Float64}()
                                    (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_prev_37568, _D_reached_37585, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_138fabfaf1df4afd8b47bb56ff410fae(__active_37606_alt_37622, _G_T_37667, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_in_dense_37625, _D_bucket_prev_37568, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, _D_reached_37585, _short_circuit_39277, finch_size(__active_37606_alt_37622, 0), finch_size(__active_37606_alt_37622, 1), finch_size(_G_T_37667, 0))
                                    _short_circuit_39277 = glam_release!(_short_circuit_39277, glam_args)
                                else
                                    _push_pull_condition_37691 = glam_release!(_push_pull_condition_37691, glam_args)
                                    _D_reached_37585 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_37606_alt_37622, 0), finch_size(G, 1), ))
                                    (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_prev_37568, _D_reached_37585, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_d961e3b7f3d14184987af9b66a6ac6c5(__active_37606_alt_37622, G, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_in_dense_37625, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, _D_reached_37585, finch_size(__active_37606_alt_37622, 0), finch_size(__active_37606_alt_37622, 1), finch_size(G, 1))
                                end
                            end
                            _D_bucket_37567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_37582 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_37588 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _D_bucket_37567, _D_bucket_prev_37568, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _condition_37588, _delta_37565, _hi_37584, _lo_37583, _start_37566, D, G, ) = kernel_acc5eb1ccf5e498c927ca95661945119(D, _D_reached_37585, _lo_37583, _hi_37584, _D_bucket_prev_37568, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_dense_37625, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _start_37566, G, _D_bucket_37567, _count_37582, _condition_37588, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_37585, 0), finch_size(_D_reached_37585, 1), finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1))
                            _D_reached_37585 = glam_release!(_D_reached_37585, glam_args)
                            _count_37582 = glam_release!(_count_37582, glam_args)
                        end
                        _condition_37588 = glam_release!(_condition_37588, glam_args)
                        break
                    end
                    _condition_37588 = glam_release!(_condition_37588, glam_args)
                    __active_37606_in_alt_37630 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, __active_37606_in_alt_37630, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _start_37566, D, G, ) = kernel_3b6e3efc90de48609c6975cb28af2761(__active_37606_in_dense_37625, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, __active_37606_alt_37622, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _start_37566, D, G, __active_37606_in_alt_37630)
                    __active_37606_in_dense_37625 = glam_release!(__active_37606_in_dense_37625, glam_args)
                    _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                    _D_bucket_prev_37568 = glam_release!(_D_bucket_prev_37568, glam_args)
                    _hi_37584 = glam_release!(_hi_37584, glam_args)
                    _lo_37583 = glam_release!(_lo_37583, glam_args)
                    if __active_37606_in_alt_37630[]
                        __active_37606_in_alt_37630 = glam_release!(__active_37606_in_alt_37630, glam_args)
                        _active_37606 = glam_release!(_active_37606, glam_args)
                        _active_37606 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_37606_alt_37622, 0), finch_size(__active_37606_alt_37622, 1), ))
                        (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _delta_37565, _start_37566, D, G, ) = kernel_b7cba415c7c94b4cafe165fb7422d497(__active_37606_alt_37622, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _G_T_37667, _G_stored_37669, _bucket_37580, _delta_37565, _start_37566, D, G, _active_37606, finch_size(__active_37606_alt_37622, 0), finch_size(__active_37606_alt_37622, 1))
                        __active_37606_alt_37622 = glam_release!(__active_37606_alt_37622, glam_args)
                    else
                        __active_37606_in_alt_37630 = glam_release!(__active_37606_in_alt_37630, glam_args)
                        __active_37606_alt_37622 = glam_release!(__active_37606_alt_37622, glam_args)
                    end
                    break
                end
                _condition_37588 = glam_release!(_condition_37588, glam_args)
                _remaining_37581 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_37589 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _G_T_37667, _G_stored_37669, _active_37606, _bucket_37580, _condition_37589, _delta_37565, _start_37566, D, G, ) = kernel_6ac4f7e7635b4733be64b30de629791d(_bucket_37580, D, _start_37566, _delta_37565, __G_T_37667_stored_37668, __G_T_37673_stored_37674, __G_T_37679_stored_37680, __G_T_37685_stored_37687, _G_T_37667, _G_stored_37669, _active_37606, G, _remaining_37581, _condition_37589, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                _hi_37584 = glam_release!(_hi_37584, glam_args)
                _lo_37583 = glam_release!(_lo_37583, glam_args)
                _remaining_37581 = glam_release!(_remaining_37581, glam_args)
            end
            _condition_37589 = glam_release!(_condition_37589, glam_args)
            __G_T_37667_stored_37668 = glam_release!(__G_T_37667_stored_37668, glam_args)
            __G_T_37673_stored_37674 = glam_release!(__G_T_37673_stored_37674, glam_args)
            __G_T_37679_stored_37680 = glam_release!(__G_T_37679_stored_37680, glam_args)
            __G_T_37685_stored_37687 = glam_release!(__G_T_37685_stored_37687, glam_args)
            _G_T_37667 = glam_release!(_G_T_37667, glam_args)
            _G_stored_37669 = glam_release!(_G_stored_37669, glam_args)
            _active_37606 = glam_release!(_active_37606, glam_args)
            _bucket_37580 = glam_release!(_bucket_37580, glam_args)
            _delta_37565 = glam_release!(_delta_37565, glam_args)
            _start_37566 = glam_release!(_start_37566, glam_args)
        else
            _condition_37603 = glam_release!(_condition_37603, glam_args)
            _G_L_37573 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_37576 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_37590 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_37591 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_37602 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_37576, _G_L_37573, _bucket_37590, _condition_37602, _delta_37565, _start_37566, D, ) = kernel_69fc80b6c93d47639f528a5585dd0ca1(_delta_37565, G, _start_37566, D, _G_L_37573, _G_H_37576, _bucket_37590, _remaining_37591, _condition_37602, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
            _remaining_37591 = glam_release!(_remaining_37591, glam_args)
            while _condition_37602[]
                _condition_37602 = glam_release!(_condition_37602, glam_args)
                _lo_37593 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_37594 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_37567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_37592 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_37601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_37567, _G_H_37576, _G_L_37573, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_1a8a6c3c084e4bd4a88e2e6e51ec1ece(_start_37566, _bucket_37590, _delta_37565, D, _G_H_37576, _G_L_37573, _lo_37593, _hi_37594, _D_bucket_37567, _count_37592, _condition_37601, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1))
                _count_37592 = glam_release!(_count_37592, glam_args)
                while _condition_37601[]
                    _condition_37601 = glam_release!(_condition_37601, glam_args)
                    _D_bucket_prev_37568 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), ))
                    _init_arg_37616 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_37617 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _bucket_37590, _delta_37565, _hi_37594, _init_arg_37616, _init_arg_37617, _lo_37593, _start_37566, D, ) = kernel_8e3d1521048f432fa2446640249c1df7(_D_bucket_37567, _G_H_37576, _G_L_37573, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _D_bucket_prev_37568, _init_arg_37616, _init_arg_37617, finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1))
                    _active_37607 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_37616[]) * Int(_init_arg_37617[]))), Int(_init_arg_37617[])), Int(_init_arg_37616[])))
                    _init_arg_37616 = glam_release!(_init_arg_37616, glam_args)
                    _init_arg_37617 = glam_release!(_init_arg_37617, glam_args)
                    _D_reached_37595 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), ))
                    _count_37592 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_37601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_37632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_37633 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _init_arg_37632, _init_arg_37633, _lo_37593, _start_37566, D, ) = kernel_3ac61056bc134ef7a6c3f6bb4a95342f(_D_bucket_37567, _G_L_37573, D, _lo_37593, _hi_37594, _D_bucket_prev_37568, _active_37607, _G_H_37576, _bucket_37590, _delta_37565, _start_37566, _D_reached_37595, _count_37592, _condition_37601, _init_arg_37632, _init_arg_37633, finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), finch_size(_G_L_37573, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_37595, 0), finch_size(_D_reached_37595, 1))
                    _D_reached_37595 = glam_release!(_D_reached_37595, glam_args)
                    _active_37607 = glam_release!(_active_37607, glam_args)
                    _count_37592 = glam_release!(_count_37592, glam_args)
                    __active_37607_alt_37631 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_37632[]) * Int(_init_arg_37633[]))), Int(_init_arg_37633[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_37632[]) + 1)), zeros(Bool, Int(_init_arg_37632[]) * Int(_init_arg_37633[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_37632[])))
                    _init_arg_37632 = glam_release!(_init_arg_37632, glam_args)
                    _init_arg_37633 = glam_release!(_init_arg_37633, glam_args)
                    __active_37607_in_dense_37634 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_37607_alt_37631, __active_37607_in_dense_37634, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_0310235b311f418d8ae7fc6c5180818f(__active_37607_alt_37631, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_in_dense_37634)
                    while _condition_37601[]
                        _condition_37601 = glam_release!(_condition_37601, glam_args)
                        _active_37607 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                        _D_reached_37595 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                        _count_37592 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_37601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_37607_alt_37631, __active_37607_in_dense_37634, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_0bc1f76d67404c69bfd08581d698f4fb(_D_bucket_prev_37568, _D_bucket_37567, _G_L_37573, D, _lo_37593, _hi_37594, __active_37607_alt_37631, __active_37607_in_dense_37634, _G_H_37576, _bucket_37590, _delta_37565, _start_37566, _active_37607, _D_reached_37595, _count_37592, _condition_37601, finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), finch_size(_G_L_37573, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_37607, 0), finch_size(_active_37607, 1), finch_size(_D_reached_37595, 0), finch_size(_D_reached_37595, 1))
                        _D_reached_37595 = glam_release!(_D_reached_37595, glam_args)
                        _count_37592 = glam_release!(_count_37592, glam_args)
                        while _condition_37601[]
                            _condition_37601 = glam_release!(_condition_37601, glam_args)
                            if __active_37607_in_dense_37634[]
                                __active_37607_in_dense_37634 = glam_release!(__active_37607_in_dense_37634, glam_args)
                                _active_37607 = glam_release!(_active_37607, glam_args)
                                _active_37607 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                                __active_37607_nnz_37637 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_37607_use_dense_37635 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_37607_to_sparse_37636 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_37607_alt_37631, __active_37607_to_sparse_37636, __active_37607_use_dense_37635, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_e0b22e53d19d4581bea0f79e6210648d(_D_bucket_prev_37568, _D_bucket_37567, __active_37607_alt_37631, _G_H_37576, _G_L_37573, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _active_37607, __active_37607_nnz_37637, __active_37607_use_dense_37635, __active_37607_to_sparse_37636, finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), finch_size(_active_37607, 0), finch_size(_active_37607, 1))
                                __active_37607_nnz_37637 = glam_release!(__active_37607_nnz_37637, glam_args)
                                if __active_37607_to_sparse_37636[]
                                    __active_37607_to_sparse_37636 = glam_release!(__active_37607_to_sparse_37636, glam_args)
                                    __active_37607_alt_37631 = glam_release!(__active_37607_alt_37631, glam_args)
                                    __active_37607_alt_37631 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_37607, 0), finch_size(_active_37607, 1), ))
                                    (__active_37607_alt_37631, __active_37607_use_dense_37635, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_95f2dc932ae548c9bff5e535685dcb88(_active_37607, __active_37607_use_dense_37635, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_alt_37631, finch_size(_active_37607, 0), finch_size(_active_37607, 1))
                                else
                                    __active_37607_to_sparse_37636 = glam_release!(__active_37607_to_sparse_37636, glam_args)
                                end
                            else
                                __active_37607_in_dense_37634 = glam_release!(__active_37607_in_dense_37634, glam_args)
                                __active_37607_alt_37631 = glam_release!(__active_37607_alt_37631, glam_args)
                                __active_37607_alt_37631 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                                (__active_37607_alt_37631, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_59676d0703ce4eb9b7c4ba396b7243e9(_D_bucket_prev_37568, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_alt_37631, finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1))
                                __active_37607_stored_37638 = glam_dimension_size(__active_37607_alt_37631, 1)
                                __active_37607_use_dense_37635 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_37607_alt_37631, __active_37607_use_dense_37635, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_fc7e768f22a746508acd8d54c6933635(__active_37607_stored_37638, __active_37607_alt_37631, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_use_dense_37635)
                                __active_37607_stored_37638 = glam_release!(__active_37607_stored_37638, glam_args)
                                if __active_37607_use_dense_37635[]
                                    _active_37607 = glam_release!(_active_37607, glam_args)
                                    _active_37607 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_37607_alt_37631, 0), finch_size(__active_37607_alt_37631, 1), ))
                                    (__active_37607_alt_37631, __active_37607_use_dense_37635, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_35b1be2db557483ea58813e375c7879b(__active_37607_alt_37631, __active_37607_use_dense_37635, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _active_37607, finch_size(__active_37607_alt_37631, 0), finch_size(__active_37607_alt_37631, 1))
                                end
                            end
                            __active_37607_in_dense_37634 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_37607_alt_37631, __active_37607_in_dense_37634, __active_37607_use_dense_37635, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_5b74c2b41d6646fbbb38c95746bf231e(__active_37607_use_dense_37635, __active_37607_alt_37631, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_in_dense_37634)
                            if __active_37607_use_dense_37635[]
                                __active_37607_use_dense_37635 = glam_release!(__active_37607_use_dense_37635, glam_args)
                                _D_reached_37595 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_37607, 0), finch_size(_G_L_37573, 1), ))
                                (__active_37607_alt_37631, __active_37607_in_dense_37634, _D_bucket_prev_37568, _D_reached_37595, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_7df5d134cb1d45d1a981e8fc0c523882(_active_37607, _D_bucket_37567, _D_bucket_prev_37568, _G_L_37573, __active_37607_alt_37631, __active_37607_in_dense_37634, _G_H_37576, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _D_reached_37595, finch_size(_active_37607, 0), finch_size(_active_37607, 1), finch_size(_G_L_37573, 1))
                                _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                            else
                                __active_37607_use_dense_37635 = glam_release!(__active_37607_use_dense_37635, glam_args)
                                _D_reached_37595 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_37607_alt_37631, 0), finch_size(_G_L_37573, 1), ))
                                (__active_37607_alt_37631, __active_37607_in_dense_37634, _D_bucket_prev_37568, _D_reached_37595, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_a52b386a12ac45deb4b2423c2588e87a(__active_37607_alt_37631, _D_bucket_37567, _D_bucket_prev_37568, _G_L_37573, __active_37607_in_dense_37634, _G_H_37576, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _D_reached_37595, finch_size(__active_37607_alt_37631, 0), finch_size(__active_37607_alt_37631, 1), finch_size(_G_L_37573, 1))
                                _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                            end
                            _D_bucket_37567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_37592 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_37601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_37607_alt_37631, __active_37607_in_dense_37634, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_0da656666b594b3bafa550dead3a8e15(D, _D_reached_37595, _lo_37593, _hi_37594, _D_bucket_prev_37568, __active_37607_alt_37631, __active_37607_in_dense_37634, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _start_37566, _D_bucket_37567, _count_37592, _condition_37601, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_37595, 0), finch_size(_D_reached_37595, 1), finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1))
                            _D_reached_37595 = glam_release!(_D_reached_37595, glam_args)
                            _count_37592 = glam_release!(_count_37592, glam_args)
                        end
                        _condition_37601 = glam_release!(_condition_37601, glam_args)
                        break
                    end
                    _condition_37601 = glam_release!(_condition_37601, glam_args)
                    __active_37607_in_alt_37639 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_37607_in_alt_37639, _G_H_37576, _G_L_37573, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_143c948a9fe44a929de294146bfa42d7(__active_37607_in_dense_37634, _G_H_37576, _G_L_37573, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_in_alt_37639)
                    __active_37607_alt_37631 = glam_release!(__active_37607_alt_37631, glam_args)
                    __active_37607_in_dense_37634 = glam_release!(__active_37607_in_dense_37634, glam_args)
                    _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                    _D_bucket_prev_37568 = glam_release!(_D_bucket_prev_37568, glam_args)
                    _active_37607 = glam_release!(_active_37607, glam_args)
                    if __active_37607_in_alt_37639[]
                        __active_37607_in_alt_37639 = glam_release!(__active_37607_in_alt_37639, glam_args)
                    else
                        __active_37607_in_alt_37639 = glam_release!(__active_37607_in_alt_37639, glam_args)
                    end
                    break
                end
                _condition_37601 = glam_release!(_condition_37601, glam_args)
                _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                _D_bucket_37567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_37567_prev_37608 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _init_arg_37618 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_37619 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_37567_prev_37608, _D_bucket_37567, _G_H_37576, _G_L_37573, _bucket_37590, _delta_37565, _init_arg_37618, _init_arg_37619, _start_37566, D, ) = kernel_f22653d6b6b44629911a51723e5c5f0b(D, _lo_37593, _hi_37594, _G_H_37576, _G_L_37573, _bucket_37590, _delta_37565, _start_37566, _D_bucket_37567, __D_bucket_37567_prev_37608, _init_arg_37618, _init_arg_37619, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1))
                _hi_37594 = glam_release!(_hi_37594, glam_args)
                _lo_37593 = glam_release!(_lo_37593, glam_args)
                _active_37609 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_37618[]) * Int(_init_arg_37619[]))), Int(_init_arg_37619[])), Int(_init_arg_37618[])))
                _init_arg_37618 = glam_release!(_init_arg_37618, glam_args)
                _init_arg_37619 = glam_release!(_init_arg_37619, glam_args)
                _D_reached_heavy_37598 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_37567, 0), finch_size(_G_H_37576, 1), ))
                _remaining_37591 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_37602 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_37614 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_37615 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_37567_prev_37608, _G_H_37576, _G_L_37573, _active_37609, _bucket_37590, _condition_37602, _delta_37565, _init_arg_37614, _init_arg_37615, _start_37566, D, ) = kernel_8210ad17ed5c4da9824f0652f7011736(_D_bucket_37567, _G_H_37576, D, _bucket_37590, _start_37566, _delta_37565, __D_bucket_37567_prev_37608, _G_L_37573, _active_37609, _D_reached_heavy_37598, _remaining_37591, _condition_37602, _init_arg_37614, _init_arg_37615, finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), finch_size(_G_H_37576, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_37598, 0), finch_size(_D_reached_heavy_37598, 1))
                _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                _D_reached_heavy_37598 = glam_release!(_D_reached_heavy_37598, glam_args)
                _remaining_37591 = glam_release!(_remaining_37591, glam_args)
                _active_37607 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_37614[]) * Int(_init_arg_37615[]))), Int(_init_arg_37615[])), Int(_init_arg_37614[])))
                _init_arg_37614 = glam_release!(_init_arg_37614, glam_args)
                _init_arg_37615 = glam_release!(_init_arg_37615, glam_args)
                _init_arg_37650 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_37651 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_37567_prev_37608, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _condition_37602, _delta_37565, _init_arg_37650, _init_arg_37651, _start_37566, D, ) = kernel_00b81f57a7fa4deba210097a1941e3c1(_active_37609, __D_bucket_37567_prev_37608, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _condition_37602, _delta_37565, _start_37566, D, _init_arg_37650, _init_arg_37651)
                _active_37609 = glam_release!(_active_37609, glam_args)
                __active_37609_alt_37649 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_37650[]) * Int(_init_arg_37651[]))), Int(_init_arg_37651[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_37650[]) + 1)), zeros(Bool, Int(_init_arg_37650[]) * Int(_init_arg_37651[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_37650[])))
                _init_arg_37650 = glam_release!(_init_arg_37650, glam_args)
                _init_arg_37651 = glam_release!(_init_arg_37651, glam_args)
                __active_37609_in_dense_37652 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _condition_37602, _delta_37565, _start_37566, D, ) = kernel_c36dc4c3dd784ed98d1605d1b7a0fb4f(__D_bucket_37567_prev_37608, __active_37609_alt_37649, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _condition_37602, _delta_37565, _start_37566, D, __active_37609_in_dense_37652)
                while _condition_37602[]
                    _condition_37602 = glam_release!(_condition_37602, glam_args)
                    _lo_37593 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_37594 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_37567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_37592 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_37601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_8015029175b14e93ac0f93140237c665(_start_37566, _bucket_37590, _delta_37565, D, __D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _lo_37593, _hi_37594, _D_bucket_37567, _count_37592, _condition_37601, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1))
                    _count_37592 = glam_release!(_count_37592, glam_args)
                    while _condition_37601[]
                        _condition_37601 = glam_release!(_condition_37601, glam_args)
                        _D_bucket_prev_37568 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), ))
                        _D_reached_37595 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), ))
                        _count_37592 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_37601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_37641 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _init_arg_37642 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _D_bucket_prev_37568, _D_bucket_37567 = _D_bucket_37567, _D_bucket_prev_37568
                        (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _init_arg_37641, _init_arg_37642, _lo_37593, _start_37566, D, ) = kernel_fc695f2085134852923207e6da7f4515(_D_bucket_37567, _G_L_37573, D, _lo_37593, _hi_37594, _active_37607, __D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _bucket_37590, _delta_37565, _start_37566, _D_bucket_prev_37568, _D_reached_37595, _count_37592, _condition_37601, _init_arg_37641, _init_arg_37642, finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), finch_size(_G_L_37573, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), finch_size(_D_reached_37595, 0), finch_size(_D_reached_37595, 1))
                        _D_reached_37595 = glam_release!(_D_reached_37595, glam_args)
                        _count_37592 = glam_release!(_count_37592, glam_args)
                        __active_37607_alt_37640 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_37641[]) * Int(_init_arg_37642[]))), Int(_init_arg_37642[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_37641[]) + 1)), zeros(Bool, Int(_init_arg_37641[]) * Int(_init_arg_37642[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_37641[])))
                        _init_arg_37641 = glam_release!(_init_arg_37641, glam_args)
                        _init_arg_37642 = glam_release!(_init_arg_37642, glam_args)
                        __active_37607_in_dense_37643 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_fde428b374844a538dedeef9c7d1abde(__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_in_dense_37643)
                        while _condition_37601[]
                            _condition_37601 = glam_release!(_condition_37601, glam_args)
                            _active_37607 = glam_release!(_active_37607, glam_args)
                            _active_37607 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                            _D_reached_37595 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                            _count_37592 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_37601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_8e585f51b72a4043800d00a184315858(_D_bucket_prev_37568, _D_bucket_37567, _G_L_37573, D, _lo_37593, _hi_37594, __D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _bucket_37590, _delta_37565, _start_37566, _active_37607, _D_reached_37595, _count_37592, _condition_37601, finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), finch_size(_G_L_37573, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_37607, 0), finch_size(_active_37607, 1), finch_size(_D_reached_37595, 0), finch_size(_D_reached_37595, 1))
                            _D_reached_37595 = glam_release!(_D_reached_37595, glam_args)
                            _count_37592 = glam_release!(_count_37592, glam_args)
                            while _condition_37601[]
                                _condition_37601 = glam_release!(_condition_37601, glam_args)
                                if __active_37607_in_dense_37643[]
                                    __active_37607_in_dense_37643 = glam_release!(__active_37607_in_dense_37643, glam_args)
                                    _active_37607 = glam_release!(_active_37607, glam_args)
                                    _active_37607 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                                    __active_37607_nnz_37646 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    __active_37607_use_dense_37644 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_37607_to_sparse_37645 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_to_sparse_37645, __active_37607_use_dense_37644, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_be581b51447a4ff39f12a2a807ef3cab(_D_bucket_prev_37568, _D_bucket_37567, __D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _active_37607, __active_37607_nnz_37646, __active_37607_use_dense_37644, __active_37607_to_sparse_37645, finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), finch_size(_active_37607, 0), finch_size(_active_37607, 1))
                                    __active_37607_nnz_37646 = glam_release!(__active_37607_nnz_37646, glam_args)
                                    if __active_37607_to_sparse_37645[]
                                        __active_37607_to_sparse_37645 = glam_release!(__active_37607_to_sparse_37645, glam_args)
                                        __active_37607_alt_37640 = glam_release!(__active_37607_alt_37640, glam_args)
                                        __active_37607_alt_37640 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_37607, 0), finch_size(_active_37607, 1), ))
                                        (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_use_dense_37644, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_131151ea2b7d4ca584f779c05e9fdfb0(_active_37607, __D_bucket_37567_prev_37608, __active_37607_use_dense_37644, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_alt_37640, finch_size(_active_37607, 0), finch_size(_active_37607, 1))
                                    else
                                        __active_37607_to_sparse_37645 = glam_release!(__active_37607_to_sparse_37645, glam_args)
                                    end
                                else
                                    __active_37607_in_dense_37643 = glam_release!(__active_37607_in_dense_37643, glam_args)
                                    __active_37607_alt_37640 = glam_release!(__active_37607_alt_37640, glam_args)
                                    __active_37607_alt_37640 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                                    (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_dcaad63def2f4646930e4063507852df(_D_bucket_prev_37568, _D_bucket_37567, __D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_alt_37640, finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1))
                                    __active_37607_stored_37647 = glam_dimension_size(__active_37607_alt_37640, 1)
                                    __active_37607_use_dense_37644 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_use_dense_37644, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_0e291bd9ade44f72be0398d0b8c2ccc0(__active_37607_stored_37647, __active_37607_alt_37640, __D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_use_dense_37644)
                                    __active_37607_stored_37647 = glam_release!(__active_37607_stored_37647, glam_args)
                                    if __active_37607_use_dense_37644[]
                                        _active_37607 = glam_release!(_active_37607, glam_args)
                                        _active_37607 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_37607_alt_37640, 0), finch_size(__active_37607_alt_37640, 1), ))
                                        (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_use_dense_37644, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_c572788c9dad440daf087d2da4fa2768(__active_37607_alt_37640, __D_bucket_37567_prev_37608, __active_37607_use_dense_37644, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _active_37607, finch_size(__active_37607_alt_37640, 0), finch_size(__active_37607_alt_37640, 1))
                                    end
                                end
                                __active_37607_in_dense_37643 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37607_use_dense_37644, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_e5b8dad60ce547e9a3fb58025744ed40(__active_37607_use_dense_37644, __D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_in_dense_37643)
                                if __active_37607_use_dense_37644[]
                                    __active_37607_use_dense_37644 = glam_release!(__active_37607_use_dense_37644, glam_args)
                                    _D_reached_37595 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_37607, 0), finch_size(_G_L_37573, 1), ))
                                    (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_prev_37568, _D_reached_37595, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_03126adb884943a495b251d170801acc(_active_37607, _D_bucket_37567, _D_bucket_prev_37568, _G_L_37573, __D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _D_reached_37595, finch_size(_active_37607, 0), finch_size(_active_37607, 1), finch_size(_G_L_37573, 1))
                                    _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                                else
                                    __active_37607_use_dense_37644 = glam_release!(__active_37607_use_dense_37644, glam_args)
                                    _D_reached_37595 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_37607_alt_37640, 0), finch_size(_G_L_37573, 1), ))
                                    (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_prev_37568, _D_reached_37595, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_4f710b21d4b648f4844da859a5d825e4(__active_37607_alt_37640, _D_bucket_37567, _D_bucket_prev_37568, _G_L_37573, __D_bucket_37567_prev_37608, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _D_reached_37595, finch_size(__active_37607_alt_37640, 0), finch_size(__active_37607_alt_37640, 1), finch_size(_G_L_37573, 1))
                                    _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                                end
                                _D_bucket_37567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                _count_37592 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_37601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_fcb7bb512a9a4d18af5318cf9a26b4d4(D, _D_reached_37595, _lo_37593, _hi_37594, _D_bucket_prev_37568, __D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _start_37566, _D_bucket_37567, _count_37592, _condition_37601, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_37595, 0), finch_size(_D_reached_37595, 1), finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1))
                                _D_reached_37595 = glam_release!(_D_reached_37595, glam_args)
                                _count_37592 = glam_release!(_count_37592, glam_args)
                            end
                            _condition_37601 = glam_release!(_condition_37601, glam_args)
                            break
                        end
                        _condition_37601 = glam_release!(_condition_37601, glam_args)
                        __active_37607_in_alt_37648 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_alt_37648, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_645e50f89d28464faec11b6b07e3047d(__active_37607_in_dense_37643, __D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_in_alt_37648)
                        __active_37607_in_dense_37643 = glam_release!(__active_37607_in_dense_37643, glam_args)
                        _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                        _D_bucket_prev_37568 = glam_release!(_D_bucket_prev_37568, glam_args)
                        if __active_37607_in_alt_37648[]
                            __active_37607_in_alt_37648 = glam_release!(__active_37607_in_alt_37648, glam_args)
                            _active_37607 = glam_release!(_active_37607, glam_args)
                            _active_37607 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_37607_alt_37640, 0), finch_size(__active_37607_alt_37640, 1), ))
                            (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_e73be45a33094ddfabfecf99e1d997be(__active_37607_alt_37640, __D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _active_37607, finch_size(__active_37607_alt_37640, 0), finch_size(__active_37607_alt_37640, 1))
                            __active_37607_alt_37640 = glam_release!(__active_37607_alt_37640, glam_args)
                        else
                            __active_37607_in_alt_37648 = glam_release!(__active_37607_in_alt_37648, glam_args)
                            __active_37607_alt_37640 = glam_release!(__active_37607_alt_37640, glam_args)
                        end
                        break
                    end
                    _condition_37601 = glam_release!(_condition_37601, glam_args)
                    _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                    _D_bucket_37567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_37609 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_heavy_37598 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _remaining_37591 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_37602 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _condition_37602, _delta_37565, _start_37566, D, ) = kernel_6bd2d9925aec4a32b8ad841a367fdfd6(D, _lo_37593, _hi_37594, __D_bucket_37567_prev_37608, _G_H_37576, _bucket_37590, _start_37566, _delta_37565, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_L_37573, _active_37607, _D_bucket_37567, _active_37609, _D_reached_heavy_37598, _remaining_37591, _condition_37602, finch_size(D, 0), finch_size(D, 1), finch_size(__D_bucket_37567_prev_37608, 0), finch_size(__D_bucket_37567_prev_37608, 1), finch_size(_G_H_37576, 1), finch_size(_active_37609, 0), finch_size(_active_37609, 1), finch_size(_D_reached_heavy_37598, 0), finch_size(_D_reached_heavy_37598, 1))
                    _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                    _D_reached_heavy_37598 = glam_release!(_D_reached_heavy_37598, glam_args)
                    _hi_37594 = glam_release!(_hi_37594, glam_args)
                    _lo_37593 = glam_release!(_lo_37593, glam_args)
                    _remaining_37591 = glam_release!(_remaining_37591, glam_args)
                    while _condition_37602[]
                        _condition_37602 = glam_release!(_condition_37602, glam_args)
                        _lo_37593 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_37594 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_37567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _count_37592 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_37601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_282fe172c53e41779d2b570786bf1441(_start_37566, _bucket_37590, _delta_37565, D, __D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _lo_37593, _hi_37594, _D_bucket_37567, _count_37592, _condition_37601, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1))
                        _count_37592 = glam_release!(_count_37592, glam_args)
                        while _condition_37601[]
                            _condition_37601 = glam_release!(_condition_37601, glam_args)
                            _D_bucket_prev_37568 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), ))
                            _D_reached_37595 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), ))
                            _count_37592 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_37601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_37641 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _init_arg_37642 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _D_bucket_prev_37568, _D_bucket_37567 = _D_bucket_37567, _D_bucket_prev_37568
                            (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _init_arg_37641, _init_arg_37642, _lo_37593, _start_37566, D, ) = kernel_767c25de4d2346e4876b9b309c470cef(_D_bucket_37567, _G_L_37573, D, _lo_37593, _hi_37594, _active_37607, __D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _active_37609, _bucket_37590, _delta_37565, _start_37566, _D_bucket_prev_37568, _D_reached_37595, _count_37592, _condition_37601, _init_arg_37641, _init_arg_37642, finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), finch_size(_G_L_37573, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), finch_size(_D_reached_37595, 0), finch_size(_D_reached_37595, 1))
                            _D_reached_37595 = glam_release!(_D_reached_37595, glam_args)
                            _count_37592 = glam_release!(_count_37592, glam_args)
                            __active_37607_alt_37640 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_37641[]) * Int(_init_arg_37642[]))), Int(_init_arg_37642[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_37641[]) + 1)), zeros(Bool, Int(_init_arg_37641[]) * Int(_init_arg_37642[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_37641[])))
                            _init_arg_37641 = glam_release!(_init_arg_37641, glam_args)
                            _init_arg_37642 = glam_release!(_init_arg_37642, glam_args)
                            __active_37607_in_dense_37643 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_d69b6befe2df4f2e90694c52acc98975(__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_in_dense_37643)
                            while _condition_37601[]
                                _condition_37601 = glam_release!(_condition_37601, glam_args)
                                _active_37607 = glam_release!(_active_37607, glam_args)
                                _active_37607 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                                _D_reached_37595 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                                _count_37592 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_37601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_4fde20ffa10648628e93a8e448a4607b(_D_bucket_prev_37568, _D_bucket_37567, _G_L_37573, D, _lo_37593, _hi_37594, __D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _active_37609, _bucket_37590, _delta_37565, _start_37566, _active_37607, _D_reached_37595, _count_37592, _condition_37601, finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1), finch_size(_G_L_37573, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_37607, 0), finch_size(_active_37607, 1), finch_size(_D_reached_37595, 0), finch_size(_D_reached_37595, 1))
                                _D_reached_37595 = glam_release!(_D_reached_37595, glam_args)
                                _count_37592 = glam_release!(_count_37592, glam_args)
                                while _condition_37601[]
                                    _condition_37601 = glam_release!(_condition_37601, glam_args)
                                    if __active_37607_in_dense_37643[]
                                        __active_37607_in_dense_37643 = glam_release!(__active_37607_in_dense_37643, glam_args)
                                        _active_37607 = glam_release!(_active_37607, glam_args)
                                        _active_37607 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                                        __active_37607_nnz_37646 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                        __active_37607_use_dense_37644 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_37607_to_sparse_37645 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_to_sparse_37645, __active_37607_use_dense_37644, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_6583843cafaa444baf7be3f5941d6287(_D_bucket_prev_37568, _D_bucket_37567, __D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _active_37607, __active_37607_nnz_37646, __active_37607_use_dense_37644, __active_37607_to_sparse_37645, finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), finch_size(_active_37607, 0), finch_size(_active_37607, 1))
                                        __active_37607_nnz_37646 = glam_release!(__active_37607_nnz_37646, glam_args)
                                        if __active_37607_to_sparse_37645[]
                                            __active_37607_to_sparse_37645 = glam_release!(__active_37607_to_sparse_37645, glam_args)
                                            __active_37607_alt_37640 = glam_release!(__active_37607_alt_37640, glam_args)
                                            __active_37607_alt_37640 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_37607, 0), finch_size(_active_37607, 1), ))
                                            (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_use_dense_37644, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_6c6ba0a1a0af4ea1ab61bcb3bc4e9058(_active_37607, __D_bucket_37567_prev_37608, __active_37607_use_dense_37644, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_alt_37640, finch_size(_active_37607, 0), finch_size(_active_37607, 1))
                                        else
                                            __active_37607_to_sparse_37645 = glam_release!(__active_37607_to_sparse_37645, glam_args)
                                        end
                                    else
                                        __active_37607_in_dense_37643 = glam_release!(__active_37607_in_dense_37643, glam_args)
                                        __active_37607_alt_37640 = glam_release!(__active_37607_alt_37640, glam_args)
                                        __active_37607_alt_37640 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1), ))
                                        (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_e1c6214883d24d2f853da7a6a38a0b82(_D_bucket_prev_37568, _D_bucket_37567, __D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_alt_37640, finch_size(_D_bucket_prev_37568, 0), finch_size(_D_bucket_prev_37568, 1))
                                        __active_37607_stored_37647 = glam_dimension_size(__active_37607_alt_37640, 1)
                                        __active_37607_use_dense_37644 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_use_dense_37644, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_28ab2bbdd2214343903c2ace3b958dc1(__active_37607_stored_37647, __active_37607_alt_37640, __D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_use_dense_37644)
                                        __active_37607_stored_37647 = glam_release!(__active_37607_stored_37647, glam_args)
                                        if __active_37607_use_dense_37644[]
                                            _active_37607 = glam_release!(_active_37607, glam_args)
                                            _active_37607 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_37607_alt_37640, 0), finch_size(__active_37607_alt_37640, 1), ))
                                            (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_use_dense_37644, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_f4f1f83b9a254d16a4badf26bda3e2a6(__active_37607_alt_37640, __D_bucket_37567_prev_37608, __active_37607_use_dense_37644, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _active_37607, finch_size(__active_37607_alt_37640, 0), finch_size(__active_37607_alt_37640, 1))
                                        end
                                    end
                                    __active_37607_in_dense_37643 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37607_use_dense_37644, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_77adeb61e3e54b37995371a024342bc9(__active_37607_use_dense_37644, __D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_in_dense_37643)
                                    if __active_37607_use_dense_37644[]
                                        __active_37607_use_dense_37644 = glam_release!(__active_37607_use_dense_37644, glam_args)
                                        _D_reached_37595 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_37607, 0), finch_size(_G_L_37573, 1), ))
                                        (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_prev_37568, _D_reached_37595, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_c5c5f98db92f40fdbcacfd11cbf3462c(_active_37607, _D_bucket_37567, _D_bucket_prev_37568, _G_L_37573, __D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _D_reached_37595, finch_size(_active_37607, 0), finch_size(_active_37607, 1), finch_size(_G_L_37573, 1))
                                        _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                                    else
                                        __active_37607_use_dense_37644 = glam_release!(__active_37607_use_dense_37644, glam_args)
                                        _D_reached_37595 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_37607_alt_37640, 0), finch_size(_G_L_37573, 1), ))
                                        (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_prev_37568, _D_reached_37595, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_b3982f2ed509416db878106970ba0904(__active_37607_alt_37640, _D_bucket_37567, _D_bucket_prev_37568, _G_L_37573, __D_bucket_37567_prev_37608, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _D_reached_37595, finch_size(__active_37607_alt_37640, 0), finch_size(__active_37607_alt_37640, 1), finch_size(_G_L_37573, 1))
                                        _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                                    end
                                    _D_bucket_37567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                    _count_37592 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    _condition_37601 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _D_bucket_prev_37568, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _condition_37601, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_2276050724bb483e965b85d66c5f46ac(D, _D_reached_37595, _lo_37593, _hi_37594, _D_bucket_prev_37568, __D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_dense_37643, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, _D_bucket_37567, _count_37592, _condition_37601, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_37595, 0), finch_size(_D_reached_37595, 1), finch_size(_D_bucket_37567, 0), finch_size(_D_bucket_37567, 1))
                                    _D_reached_37595 = glam_release!(_D_reached_37595, glam_args)
                                    _count_37592 = glam_release!(_count_37592, glam_args)
                                end
                                _condition_37601 = glam_release!(_condition_37601, glam_args)
                                break
                            end
                            _condition_37601 = glam_release!(_condition_37601, glam_args)
                            __active_37607_in_alt_37648 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37607_in_alt_37648, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_90b60121e3f54c2cb8c93f9da88cc80d(__active_37607_in_dense_37643, __D_bucket_37567_prev_37608, __active_37607_alt_37640, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, __active_37607_in_alt_37648)
                            __active_37607_in_dense_37643 = glam_release!(__active_37607_in_dense_37643, glam_args)
                            _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                            _D_bucket_prev_37568 = glam_release!(_D_bucket_prev_37568, glam_args)
                            if __active_37607_in_alt_37648[]
                                __active_37607_in_alt_37648 = glam_release!(__active_37607_in_alt_37648, glam_args)
                                _active_37607 = glam_release!(_active_37607, glam_args)
                                _active_37607 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_37607_alt_37640, 0), finch_size(__active_37607_alt_37640, 1), ))
                                (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, ) = kernel_2fab6ce55e034628a5c5e07c1f96900f(__active_37607_alt_37640, __D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37609, _bucket_37590, _delta_37565, _hi_37594, _lo_37593, _start_37566, D, _active_37607, finch_size(__active_37607_alt_37640, 0), finch_size(__active_37607_alt_37640, 1))
                                __active_37607_alt_37640 = glam_release!(__active_37607_alt_37640, glam_args)
                            else
                                __active_37607_in_alt_37648 = glam_release!(__active_37607_in_alt_37648, glam_args)
                                __active_37607_alt_37640 = glam_release!(__active_37607_alt_37640, glam_args)
                            end
                            break
                        end
                        _condition_37601 = glam_release!(_condition_37601, glam_args)
                        _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                        _D_bucket_37567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, D, ) = kernel_2347a1cb420e41aab4fea2d74181ecae(D, _lo_37593, _hi_37594, __D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, _D_bucket_37567, finch_size(D, 0), finch_size(D, 1))
                        _hi_37594 = glam_release!(_hi_37594, glam_args)
                        _lo_37593 = glam_release!(_lo_37593, glam_args)
                        if __active_37609_in_dense_37652[]
                            __active_37609_in_dense_37652 = glam_release!(__active_37609_in_dense_37652, glam_args)
                            _active_37609 = glam_release!(_active_37609, glam_args)
                            _active_37609 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_37567_prev_37608, 0), finch_size(__D_bucket_37567_prev_37608, 1), ))
                            __active_37609_nnz_37655 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __active_37609_use_dense_37653 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_37609_to_sparse_37654 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_to_sparse_37654, __active_37609_use_dense_37653, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, D, ) = kernel_743fcf2ed8384b93877d8801a74313f7(__D_bucket_37567_prev_37608, _D_bucket_37567, __active_37609_alt_37649, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _start_37566, D, _active_37609, __active_37609_nnz_37655, __active_37609_use_dense_37653, __active_37609_to_sparse_37654, finch_size(__D_bucket_37567_prev_37608, 0), finch_size(__D_bucket_37567_prev_37608, 1), finch_size(_active_37609, 0), finch_size(_active_37609, 1))
                            __active_37609_nnz_37655 = glam_release!(__active_37609_nnz_37655, glam_args)
                            if __active_37609_to_sparse_37654[]
                                __active_37609_to_sparse_37654 = glam_release!(__active_37609_to_sparse_37654, glam_args)
                                __active_37609_alt_37649 = glam_release!(__active_37609_alt_37649, glam_args)
                                __active_37609_alt_37649 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_37609, 0), finch_size(_active_37609, 1), ))
                                (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_use_dense_37653, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, D, ) = kernel_097183169ebf41f6ab4aed0a37a5bcef(_active_37609, __D_bucket_37567_prev_37608, __active_37609_use_dense_37653, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _start_37566, D, __active_37609_alt_37649, finch_size(_active_37609, 0), finch_size(_active_37609, 1))
                            else
                                __active_37609_to_sparse_37654 = glam_release!(__active_37609_to_sparse_37654, glam_args)
                            end
                        else
                            __active_37609_in_dense_37652 = glam_release!(__active_37609_in_dense_37652, glam_args)
                            __active_37609_alt_37649 = glam_release!(__active_37609_alt_37649, glam_args)
                            __active_37609_alt_37649 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_37567_prev_37608, 0), finch_size(__D_bucket_37567_prev_37608, 1), ))
                            (__D_bucket_37567_prev_37608, __active_37609_alt_37649, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, D, ) = kernel_065ae6ef5aa0451a80f4398041d1e9e8(__D_bucket_37567_prev_37608, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, D, __active_37609_alt_37649, finch_size(__D_bucket_37567_prev_37608, 0), finch_size(__D_bucket_37567_prev_37608, 1))
                            __active_37609_stored_37656 = glam_dimension_size(__active_37609_alt_37649, 1)
                            __active_37609_use_dense_37653 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_use_dense_37653, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, D, ) = kernel_a5036468e8e94393bdffce72cdd12912(__active_37609_stored_37656, __active_37609_alt_37649, __D_bucket_37567_prev_37608, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, D, __active_37609_use_dense_37653)
                            __active_37609_stored_37656 = glam_release!(__active_37609_stored_37656, glam_args)
                            if __active_37609_use_dense_37653[]
                                _active_37609 = glam_release!(_active_37609, glam_args)
                                _active_37609 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_37609_alt_37649, 0), finch_size(__active_37609_alt_37649, 1), ))
                                (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_use_dense_37653, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, D, ) = kernel_2f07362549924abbb5a28378870b97d5(__active_37609_alt_37649, __D_bucket_37567_prev_37608, __active_37609_use_dense_37653, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _start_37566, D, _active_37609, finch_size(__active_37609_alt_37649, 0), finch_size(__active_37609_alt_37649, 1))
                            end
                        end
                        __active_37609_in_dense_37652 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, __active_37609_use_dense_37653, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, D, ) = kernel_2e641353fef1465ca7fb91e674f2d3dd(__active_37609_use_dense_37653, __D_bucket_37567_prev_37608, __active_37609_alt_37649, _D_bucket_37567, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, D, __active_37609_in_dense_37652)
                        if __active_37609_use_dense_37653[]
                            __active_37609_use_dense_37653 = glam_release!(__active_37609_use_dense_37653, glam_args)
                            _D_reached_heavy_37598 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_37609, 0), finch_size(_G_H_37576, 1), ))
                            (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_reached_heavy_37598, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, D, ) = kernel_4c84306679e743eb8b97cbd24487942f(_active_37609, _D_bucket_37567, __D_bucket_37567_prev_37608, _G_H_37576, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_L_37573, _active_37607, _bucket_37590, _delta_37565, _start_37566, D, _D_reached_heavy_37598, finch_size(_active_37609, 0), finch_size(_active_37609, 1), finch_size(_G_H_37576, 1))
                            _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                        else
                            __active_37609_use_dense_37653 = glam_release!(__active_37609_use_dense_37653, glam_args)
                            _D_reached_heavy_37598 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_37609_alt_37649, 0), finch_size(_G_H_37576, 1), ))
                            (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _D_reached_heavy_37598, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, D, ) = kernel_31bcbf66cf004aa5bbe134bcf27dc80d(__active_37609_alt_37649, _D_bucket_37567, __D_bucket_37567_prev_37608, _G_H_37576, __active_37609_in_dense_37652, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _delta_37565, _start_37566, D, _D_reached_heavy_37598, finch_size(__active_37609_alt_37649, 0), finch_size(__active_37609_alt_37649, 1), finch_size(_G_H_37576, 1))
                            _D_bucket_37567 = glam_release!(_D_bucket_37567, glam_args)
                        end
                        _remaining_37591 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_37602 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _bucket_37590, _condition_37602, _delta_37565, _start_37566, D, ) = kernel_d7c576e639be491d92241066d9f25f5a(D, _D_reached_heavy_37598, _bucket_37590, _start_37566, _delta_37565, __D_bucket_37567_prev_37608, __active_37609_alt_37649, __active_37609_in_dense_37652, _G_H_37576, _G_L_37573, _active_37607, _active_37609, _remaining_37591, _condition_37602, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_37598, 0), finch_size(_D_reached_heavy_37598, 1))
                        _D_reached_heavy_37598 = glam_release!(_D_reached_heavy_37598, glam_args)
                        _remaining_37591 = glam_release!(_remaining_37591, glam_args)
                    end
                    _condition_37602 = glam_release!(_condition_37602, glam_args)
                    break
                end
                _condition_37602 = glam_release!(_condition_37602, glam_args)
                __active_37609_in_alt_37657 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_37609_in_alt_37657, D, ) = kernel_80a33f77497f4905aa0084438f459442(__active_37609_in_dense_37652, D, __active_37609_in_alt_37657)
                __D_bucket_37567_prev_37608 = glam_release!(__D_bucket_37567_prev_37608, glam_args)
                __active_37609_alt_37649 = glam_release!(__active_37609_alt_37649, glam_args)
                __active_37609_in_dense_37652 = glam_release!(__active_37609_in_dense_37652, glam_args)
                _G_H_37576 = glam_release!(_G_H_37576, glam_args)
                _G_L_37573 = glam_release!(_G_L_37573, glam_args)
                _active_37607 = glam_release!(_active_37607, glam_args)
                _active_37609 = glam_release!(_active_37609, glam_args)
                _bucket_37590 = glam_release!(_bucket_37590, glam_args)
                _delta_37565 = glam_release!(_delta_37565, glam_args)
                _start_37566 = glam_release!(_start_37566, glam_args)
                if __active_37609_in_alt_37657[]
                    __active_37609_in_alt_37657 = glam_release!(__active_37609_in_alt_37657, glam_args)
                else
                    __active_37609_in_alt_37657 = glam_release!(__active_37609_in_alt_37657, glam_args)
                end
                break
            end
            _condition_37602 = glam_release!(_condition_37602, glam_args)
            _G_H_37576 = glam_release!(_G_H_37576, glam_args)
            _G_L_37573 = glam_release!(_G_L_37573, glam_args)
            _bucket_37590 = glam_release!(_bucket_37590, glam_args)
            _delta_37565 = glam_release!(_delta_37565, glam_args)
            _start_37566 = glam_release!(_start_37566, glam_args)
        end
    else
        _condition_37605 = glam_release!(_condition_37605, glam_args)
        _changed_37787 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (___active_37611_alt_37658_stored_37699, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _changed_37787, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, ) = kernel_84fe8ef7ec99416787a585e18c584291(___active_37611_alt_37658_stored_37699, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, _changed_37787)
        while _changed_37787[]
            _changed_37787 = glam_release!(_changed_37787, glam_args)
            _D_prev_37610 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_37620 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_37621 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (___active_37611_alt_37658_stored_37699, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _D_prev_37610, _init_arg_37620, _init_arg_37621, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, ) = kernel_f53e9436be7a4eb7ba0d7d34987c1907(D, ___active_37611_alt_37658_stored_37699, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, G, _D_prev_37610, _init_arg_37620, _init_arg_37621, finch_size(D, 0), finch_size(D, 1))
            _active_37611 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_37620[]) * Int(_init_arg_37621[]))), Int(_init_arg_37621[])), Int(_init_arg_37620[])))
            _init_arg_37620 = glam_release!(_init_arg_37620, glam_args)
            _init_arg_37621 = glam_release!(_init_arg_37621, glam_args)
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_37659 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_37660 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (___active_37611_alt_37658_stored_37699, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _D_prev_37610, _init_arg_37659, _init_arg_37660, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, ) = kernel_ca72212ec16e4708b7c251fd9556d521(D, G, _active_37611, ___active_37611_alt_37658_stored_37699, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _D_prev_37610, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D_new, _init_arg_37659, _init_arg_37660, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _active_37611 = glam_release!(_active_37611, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_37611_alt_37658 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_37659[]) * Int(_init_arg_37660[]))), Int(_init_arg_37660[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_37659[]) + 1)), zeros(Bool, Int(_init_arg_37659[]) * Int(_init_arg_37660[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_37659[])))
            _init_arg_37659 = glam_release!(_init_arg_37659, glam_args)
            _init_arg_37660 = glam_release!(_init_arg_37660, glam_args)
            __active_37611_in_dense_37661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_37750 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (___active_37611_alt_37658_stored_37699, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _D_prev_37610, _changed_37750, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, ) = kernel_1949949f77f54acb98591f43ad46e872(___active_37611_alt_37658_stored_37699, __active_37611_alt_37658, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _D_prev_37610, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, __active_37611_in_dense_37661, _changed_37750)
            while _changed_37750[]
                _changed_37750 = glam_release!(_changed_37750, glam_args)
                _active_37611 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_37610, 0), finch_size(_D_prev_37610, 1), ))
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_37610, 0), finch_size(_D_prev_37610, 1), ))
                (___active_37611_alt_37658_stored_37699, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _D_prev_37610, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, D_new, G, ) = kernel_0357cb61cfd446deb4b077c5ef36a345(_D_prev_37610, D, G, ___active_37611_alt_37658_stored_37699, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, _active_37611, D_new, finch_size(_D_prev_37610, 0), finch_size(_D_prev_37610, 1), finch_size(G, 1), finch_size(_active_37611, 0), finch_size(_active_37611, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                _G_T_37692 = glam_transpose(G, (1, 0,))
                _G_stored_37694 = glam_dimension_size(G, 1)
                __G_T_37692_stored_37693 = glam_dimension_size(_G_T_37692, 1)
                __G_T_37698_stored_37700 = glam_dimension_size(_G_T_37692, 1)
                _changed_37705 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___active_37611_alt_37658_stored_37699, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _D_prev_37610, _G_T_37692, _G_stored_37694, _active_37611, _changed_37705, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, D_new, G, ) = kernel_09c05bd524e34c50a2ea7b9336235f2b(___active_37611_alt_37658_stored_37699, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _D_prev_37610, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, D_new, G, _changed_37705)
                while _changed_37705[]
                    _changed_37705 = glam_release!(_changed_37705, glam_args)
                    ____active_37611_alt_37658_stored_37699_prev_37706 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    ___active_37611_alt_37658_prev_37708 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_37611_alt_37658, 0), finch_size(__active_37611_alt_37658, 1), ))
                    ___active_37611_in_dense_37661_prev_37712 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_37611_nnz_37664_prev_37714 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ___active_37611_stored_37665_prev_37716 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    ___active_37611_to_sparse_37663_prev_37718 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_37611_use_dense_37662_prev_37720 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_prev_37610_prev_37722 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_37610, 0), finch_size(_D_prev_37610, 1), ))
                    __active_37611_prev_37726 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_37611, 0), finch_size(_active_37611, 1), ))
                    __push_pull_condition_37697_prev_37730 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_condition_37704_prev_37732 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_cost_37695_prev_37734 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __push_pull_cost_37696_prev_37736 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __push_pull_cost_37702_prev_37738 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __push_pull_cost_37703_prev_37740 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_prev_37742 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_new_prev_37746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D_new, 0), finch_size(D_new, 1), ))
                    (____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, ) = kernel_830b595db64b4973886b4232cfcc2955(___active_37611_alt_37658_stored_37699, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _D_prev_37610, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, D_new, __G_T_37692_stored_37693, __G_T_37698_stored_37700, _G_T_37692, _G_stored_37694, G, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __active_37611_prev_37726, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_prev_37742, _D_new_prev_37746, finch_size(__active_37611_alt_37658, 0), finch_size(__active_37611_alt_37658, 1), finch_size(_D_prev_37610, 0), finch_size(_D_prev_37610, 1), finch_size(_active_37611, 0), finch_size(_active_37611, 1), finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                    D_new = glam_release!(D_new, glam_args)
                    if __active_37611_in_dense_37661[]
                        __active_37611_in_dense_37661 = glam_release!(__active_37611_in_dense_37661, glam_args)
                        _active_37611 = glam_release!(_active_37611, glam_args)
                        _active_37611 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_37610, 0), finch_size(_D_prev_37610, 1), ))
                        __active_37611_nnz_37664 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __active_37611_use_dense_37662 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_37611_to_sparse_37663 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, ) = kernel_7142e9756fa344148e512bd9ac2838de(_D_prev_37610, D, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_prev_37726, __active_37611_stored_37665, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37742, _G_T_37692, _G_stored_37694, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, G, _active_37611, __active_37611_nnz_37664, __active_37611_use_dense_37662, __active_37611_to_sparse_37663, finch_size(_D_prev_37610, 0), finch_size(_D_prev_37610, 1), finch_size(_active_37611, 0), finch_size(_active_37611, 1))
                        if __active_37611_to_sparse_37663[]
                            __active_37611_alt_37658 = glam_release!(__active_37611_alt_37658, glam_args)
                            __active_37611_alt_37658 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_37611, 0), finch_size(_active_37611, 1), ))
                            (____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, ) = kernel_2d34f509f1934f199b925782c8bf88d5(_active_37611, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, __active_37611_alt_37658, finch_size(_active_37611, 0), finch_size(_active_37611, 1))
                        end
                    else
                        __active_37611_in_dense_37661 = glam_release!(__active_37611_in_dense_37661, glam_args)
                        __active_37611_alt_37658 = glam_release!(__active_37611_alt_37658, glam_args)
                        __active_37611_alt_37658 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_37610, 0), finch_size(_D_prev_37610, 1), ))
                        (____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_to_sparse_37663, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, ) = kernel_b8ef1a1876174e9ab387aa6240af4db6(_D_prev_37610, D, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_to_sparse_37663, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, G, __active_37611_alt_37658, finch_size(_D_prev_37610, 0), finch_size(_D_prev_37610, 1))
                        __active_37611_stored_37665 = glam_dimension_size(__active_37611_alt_37658, 1)
                        __active_37611_use_dense_37662 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, ) = kernel_63ccb3081fe947fa8733f8efe57f82f0(__active_37611_stored_37665, __active_37611_alt_37658, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_to_sparse_37663, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, __active_37611_use_dense_37662)
                        if __active_37611_use_dense_37662[]
                            _active_37611 = glam_release!(_active_37611, glam_args)
                            _active_37611 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_37611_alt_37658, 0), finch_size(__active_37611_alt_37658, 1), ))
                            (____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, ) = kernel_16b0a843307f4882b99b72d3a4e57183(__active_37611_alt_37658, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, _active_37611, finch_size(__active_37611_alt_37658, 0), finch_size(__active_37611_alt_37658, 1))
                        end
                    end
                    __active_37611_in_dense_37661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, ) = kernel_8844c5df35b143d4a7b0e037cdc4fe8b(__active_37611_use_dense_37662, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, __active_37611_in_dense_37661)
                    if __active_37611_use_dense_37662[]
                        _push_pull_cost_37695 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_37696 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_37697 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, ) = kernel_3e545afd08ab41ab86ea33a74b160d1c(_active_37611, D, _D_prev_37610, _G_T_37692, __G_T_37692_stored_37693, G, _G_stored_37694, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37742, _push_pull_condition_37704, _push_pull_cost_37702, _push_pull_cost_37703, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_condition_37697, finch_size(_active_37611, 0), finch_size(_active_37611, 1))
                        if _push_pull_condition_37697[]
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_37611, 0), finch_size(_G_T_37692, 0), ))
                            _short_circuit_43756 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, D_new, G, ) = kernel_4911b8d40f004239843d13a535324857(_active_37611, _G_T_37692, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_stored_37694, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, D_new, _short_circuit_43756, finch_size(_active_37611, 0), finch_size(_active_37611, 1), finch_size(_G_T_37692, 0))
                            _short_circuit_43756 = glam_release!(_short_circuit_43756, glam_args)
                        else
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_37611, 0), finch_size(G, 1), ))
                            (____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, D_new, G, ) = kernel_e8dfd445c9a645b3b6621e10563cd2fa(_active_37611, G, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, D_new, finch_size(_active_37611, 0), finch_size(_active_37611, 1), finch_size(G, 1))
                        end
                    else
                        (____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_cost_37695, _push_pull_cost_37696, D, G, ) = kernel_7573c24b89df444eb33f2347204e731c(__active_37611_alt_37658, D, _D_prev_37610, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_cost_37695, _push_pull_cost_37696, G, finch_size(__active_37611_alt_37658, 0), finch_size(__active_37611_alt_37658, 1))
                        ___active_37611_alt_37658_stored_37699 = glam_dimension_size(__active_37611_alt_37658, 1)
                        _push_pull_cost_37702 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_37703 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_37704 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, ) = kernel_ca785cc2f2f4416495b499b5fd6d5bc8(__active_37611_alt_37658, _G_T_37692, ___active_37611_alt_37658_stored_37699, __G_T_37698_stored_37700, G, _G_stored_37694, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _active_37611, _push_pull_condition_37697, _push_pull_cost_37695, _push_pull_cost_37696, D, _push_pull_cost_37702, _push_pull_cost_37703, _push_pull_condition_37704)
                        if _push_pull_condition_37704[]
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_37611_alt_37658, 0), finch_size(_G_T_37692, 0), ))
                            _short_circuit_44067 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, D_new, G, ) = kernel_c7e709fd32cb4e1d9000e6035c1a4c80(__active_37611_alt_37658, _G_T_37692, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, G, D_new, _short_circuit_44067, finch_size(__active_37611_alt_37658, 0), finch_size(__active_37611_alt_37658, 1), finch_size(_G_T_37692, 0))
                            _short_circuit_44067 = glam_release!(_short_circuit_44067, glam_args)
                        else
                            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_37611_alt_37658, 0), finch_size(G, 1), ))
                            (____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, D_new, G, ) = kernel_959bf527fed2475a9bc4d4268c7f923f(__active_37611_alt_37658, G, ____active_37611_alt_37658_stored_37699_prev_37706, ___active_37611_alt_37658_prev_37708, ___active_37611_alt_37658_stored_37699, ___active_37611_in_dense_37661_prev_37712, ___active_37611_nnz_37664_prev_37714, ___active_37611_stored_37665_prev_37716, ___active_37611_to_sparse_37663_prev_37718, ___active_37611_use_dense_37662_prev_37720, __D_prev_37610_prev_37722, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_prev_37726, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, __push_pull_condition_37697_prev_37730, __push_pull_condition_37704_prev_37732, __push_pull_cost_37695_prev_37734, __push_pull_cost_37696_prev_37736, __push_pull_cost_37702_prev_37738, __push_pull_cost_37703_prev_37740, _D_new_prev_37746, _D_prev_37610, _D_prev_37742, _G_T_37692, _G_stored_37694, _active_37611, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, D_new, finch_size(__active_37611_alt_37658, 0), finch_size(__active_37611_alt_37658, 1), finch_size(G, 1))
                        end
                    end
                    ____active_37611_alt_37658_stored_37699_changed_37707 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_37611_alt_37658_changed_37711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_37611_in_dense_37661_changed_37713 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_37611_nnz_37664_changed_37715 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_37611_stored_37665_changed_37717 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_37611_to_sparse_37663_changed_37719 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    ___active_37611_use_dense_37662_changed_37721 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_prev_37610_changed_37725 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_37611_changed_37729 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_condition_37697_changed_37731 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_condition_37704_changed_37733 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_cost_37695_changed_37735 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_cost_37696_changed_37737 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_cost_37702_changed_37739 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __push_pull_cost_37703_changed_37741 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_37745 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_new_changed_37749 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_37705 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___active_37611_alt_37658_stored_37699, __G_T_37692_stored_37693, __G_T_37698_stored_37700, __active_37611_alt_37658, __active_37611_in_dense_37661, __active_37611_nnz_37664, __active_37611_stored_37665, __active_37611_to_sparse_37663, __active_37611_use_dense_37662, _D_prev_37610, _G_T_37692, _G_stored_37694, _active_37611, _changed_37705, _push_pull_condition_37697, _push_pull_condition_37704, _push_pull_cost_37695, _push_pull_cost_37696, _push_pull_cost_37702, _push_pull_cost_37703, D, D_new, G, ) = kernel_ccaa08502f894d4684e5b452626f95b1(D, D_new, ___active_37611_alt_37658_stored_37699, ____active_37611_alt_37658_stored_37699_prev_37706, __active_37611_alt_37658, ___active_37611_alt_37658_prev_37708, __active_37611_in_dense_37661, ___active_37611_in_dense_37661_prev_37712, __active_37611_nnz_37664, ___active_37611_nnz_37664_prev_37714, __active_37611_stored_37665, ___active_37611_stored_37665_prev_37716, __active_37611_to_sparse_37663, ___active_37611_to_sparse_37663_prev_37718, __active_37611_use_dense_37662, ___active_37611_use_dense_37662_prev_37720, _D_prev_37610, __D_prev_37610_prev_37722, _active_37611, __active_37611_prev_37726, _push_pull_condition_37697, __push_pull_condition_37697_prev_37730, _push_pull_condition_37704, __push_pull_condition_37704_prev_37732, _push_pull_cost_37695, __push_pull_cost_37695_prev_37734, _push_pull_cost_37696, __push_pull_cost_37696_prev_37736, _push_pull_cost_37702, __push_pull_cost_37702_prev_37738, _push_pull_cost_37703, __push_pull_cost_37703_prev_37740, _D_prev_37742, _D_new_prev_37746, __G_T_37692_stored_37693, __G_T_37698_stored_37700, _G_T_37692, _G_stored_37694, G, ____active_37611_alt_37658_stored_37699_changed_37707, ___active_37611_alt_37658_changed_37711, ___active_37611_in_dense_37661_changed_37713, ___active_37611_nnz_37664_changed_37715, ___active_37611_stored_37665_changed_37717, ___active_37611_to_sparse_37663_changed_37719, ___active_37611_use_dense_37662_changed_37721, __D_prev_37610_changed_37725, __active_37611_changed_37729, __push_pull_condition_37697_changed_37731, __push_pull_condition_37704_changed_37733, __push_pull_cost_37695_changed_37735, __push_pull_cost_37696_changed_37737, __push_pull_cost_37702_changed_37739, __push_pull_cost_37703_changed_37741, _D_changed_37745, _D_new_changed_37749, _changed_37705, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(__active_37611_alt_37658, 0), finch_size(__active_37611_alt_37658, 1), finch_size(_D_prev_37610, 0), finch_size(_D_prev_37610, 1), finch_size(_active_37611, 0), finch_size(_active_37611, 1))
                    ____active_37611_alt_37658_stored_37699_changed_37707 = glam_release!(____active_37611_alt_37658_stored_37699_changed_37707, glam_args)
                    ____active_37611_alt_37658_stored_37699_prev_37706 = glam_release!(____active_37611_alt_37658_stored_37699_prev_37706, glam_args)
                    ___active_37611_alt_37658_changed_37711 = glam_release!(___active_37611_alt_37658_changed_37711, glam_args)
                    ___active_37611_alt_37658_prev_37708 = glam_release!(___active_37611_alt_37658_prev_37708, glam_args)
                    ___active_37611_in_dense_37661_changed_37713 = glam_release!(___active_37611_in_dense_37661_changed_37713, glam_args)
                    ___active_37611_in_dense_37661_prev_37712 = glam_release!(___active_37611_in_dense_37661_prev_37712, glam_args)
                    ___active_37611_nnz_37664_changed_37715 = glam_release!(___active_37611_nnz_37664_changed_37715, glam_args)
                    ___active_37611_nnz_37664_prev_37714 = glam_release!(___active_37611_nnz_37664_prev_37714, glam_args)
                    ___active_37611_stored_37665_changed_37717 = glam_release!(___active_37611_stored_37665_changed_37717, glam_args)
                    ___active_37611_stored_37665_prev_37716 = glam_release!(___active_37611_stored_37665_prev_37716, glam_args)
                    ___active_37611_to_sparse_37663_changed_37719 = glam_release!(___active_37611_to_sparse_37663_changed_37719, glam_args)
                    ___active_37611_to_sparse_37663_prev_37718 = glam_release!(___active_37611_to_sparse_37663_prev_37718, glam_args)
                    ___active_37611_use_dense_37662_changed_37721 = glam_release!(___active_37611_use_dense_37662_changed_37721, glam_args)
                    ___active_37611_use_dense_37662_prev_37720 = glam_release!(___active_37611_use_dense_37662_prev_37720, glam_args)
                    __D_prev_37610_changed_37725 = glam_release!(__D_prev_37610_changed_37725, glam_args)
                    __D_prev_37610_prev_37722 = glam_release!(__D_prev_37610_prev_37722, glam_args)
                    __active_37611_changed_37729 = glam_release!(__active_37611_changed_37729, glam_args)
                    __active_37611_prev_37726 = glam_release!(__active_37611_prev_37726, glam_args)
                    __push_pull_condition_37697_changed_37731 = glam_release!(__push_pull_condition_37697_changed_37731, glam_args)
                    __push_pull_condition_37697_prev_37730 = glam_release!(__push_pull_condition_37697_prev_37730, glam_args)
                    __push_pull_condition_37704_changed_37733 = glam_release!(__push_pull_condition_37704_changed_37733, glam_args)
                    __push_pull_condition_37704_prev_37732 = glam_release!(__push_pull_condition_37704_prev_37732, glam_args)
                    __push_pull_cost_37695_changed_37735 = glam_release!(__push_pull_cost_37695_changed_37735, glam_args)
                    __push_pull_cost_37695_prev_37734 = glam_release!(__push_pull_cost_37695_prev_37734, glam_args)
                    __push_pull_cost_37696_changed_37737 = glam_release!(__push_pull_cost_37696_changed_37737, glam_args)
                    __push_pull_cost_37696_prev_37736 = glam_release!(__push_pull_cost_37696_prev_37736, glam_args)
                    __push_pull_cost_37702_changed_37739 = glam_release!(__push_pull_cost_37702_changed_37739, glam_args)
                    __push_pull_cost_37702_prev_37738 = glam_release!(__push_pull_cost_37702_prev_37738, glam_args)
                    __push_pull_cost_37703_changed_37741 = glam_release!(__push_pull_cost_37703_changed_37741, glam_args)
                    __push_pull_cost_37703_prev_37740 = glam_release!(__push_pull_cost_37703_prev_37740, glam_args)
                    _D_changed_37745 = glam_release!(_D_changed_37745, glam_args)
                    _D_new_changed_37749 = glam_release!(_D_new_changed_37749, glam_args)
                    _D_new_prev_37746 = glam_release!(_D_new_prev_37746, glam_args)
                    _D_prev_37742 = glam_release!(_D_prev_37742, glam_args)
                end
                _changed_37705 = glam_release!(_changed_37705, glam_args)
                break
            end
            _changed_37750 = glam_release!(_changed_37750, glam_args)
            __active_37611_in_alt_37666 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_37611_in_alt_37666, D, ) = kernel_80a33f77497f4905aa0084438f459442(__active_37611_in_dense_37661, D, __active_37611_in_alt_37666)
            __active_37611_alt_37658 = glam_release!(__active_37611_alt_37658, glam_args)
            __active_37611_in_dense_37661 = glam_release!(__active_37611_in_dense_37661, glam_args)
            _D_prev_37610 = glam_release!(_D_prev_37610, glam_args)
            _active_37611 = glam_release!(_active_37611, glam_args)
            D_new = glam_release!(D_new, glam_args)
            if __active_37611_in_alt_37666[]
                __active_37611_in_alt_37666 = glam_release!(__active_37611_in_alt_37666, glam_args)
            else
                __active_37611_in_alt_37666 = glam_release!(__active_37611_in_alt_37666, glam_args)
            end
            break
        end
        _changed_37787 = glam_release!(_changed_37787, glam_args)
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
