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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#6800 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#6801 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#6801, D, G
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
    Finch.@finch_kernel function kernel_289933ca1fda4a7a8c430d3af78e3307(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #total#6772 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#6773 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#6784 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#6799 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#6799, #delta#6768, #start#6769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_e4a1247e796f4a9198f3d6cf963c4833(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v2 .= 0.0
        for v12 = 1:v8
            for v13 = 1:v9
                v2[] += ifelse(!isequal(v0[v13,v12],Inf),abs(v0[v13,v12]),0.0)
            end
        end
        v3 .= 0
        for v14 = 1:v8
            for v15 = 1:v9
                v3[] += !isequal(v0[v15,v14],Inf)
            end
        end
        v4 .= 0.0
        v4[] <<Finch.initwrite(0.0)>>= ifelse((v2[] > 0),(v2[] / v3[]),1.0)
        v5 .= Inf
        for v16 = 1:v10
            for v17 = 1:v11
                v5[] <<min>>= v1[v17,v16]
            end
        end
        v6 .= true
        for v18 = 1:v8
            for v19 = 1:v9
                v6[] &= Finch.or(isequal(v0[v19,v18],Inf),!((v4[] <= v0[v19,v18])))
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v6[]
        return v7,v4,v5,v1,v0
    end
end)

# block kernel 2
# arguments: #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#6785 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#6786 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6791 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#6785, #condition#6791, #delta#6768, #start#6769, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9aebb883c9b74fd8b206cc0bfcfa468c(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#6785 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6791 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#6837 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#6837_staged#7011 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #G_T#6837, #bucket#6785, #condition#6791, #delta#6768, #start#6769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_c3e775bddbe145d780a49359fec6b44c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v14,v15)
        v7 .= Inf
        for v16 = 1:v8
            for v17 = 1:v9
                if !isequal(v0[v17,v16],Inf)
                    v7[v16,v17] <<Finch.initwrite(Inf)>>= v0[v17,v16]
                end
            end
        end
        v6 .= Inf
        for v18 = 1:v14
            for v19 = 1:v15
                if !isequal(v7[v19,v18],Inf)
                    v6[v19,v18] <<Finch.initwrite(Inf)>>= v7[v19,v18]
                end
            end
        end
        return v6,v1,v2,v3,v4,v5,v0
    end
end)

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#6837_stored#6839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6837 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#6840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#6785 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6791 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#6813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#6837_stored#6839, #G_T#6837, #G_nonfill#6813, #G_stored#6840, #bucket#6785, #condition#6791, #delta#6768, #start#6769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_25fc28211e7a46c1b60eaedbf1254eab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        for v18 = 1:v10
            for v19 = 1:v11
                if !isequal(!isequal(v0[v19,v18],Inf),false)
                    v9[v19,v18] <<Finch.initwrite(false)>>= !isequal(v0[v19,v18],Inf)
                end
            end
        end
        return v1,v2,v9,v3,v4,v5,v6,v7,v8,v0
    end
end)

# block kernel 5
# arguments: #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#6785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#6837_stored#6839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6837 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#6813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#6788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#6787 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6790 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6837_stored#6839, #D_frontier#6770, #G_T#6837, #G_nonfill#6813, #G_stored#6840, #bucket#6785, #condition#6790, #delta#6768, #hi#6789, #lo#6788, #start#6769, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_7b965bdfa3974eca876c0f6b1f6a9dea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v23)
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v11 .= Inf
        for v24 = 1:v14
            for v25 = 1:v15
                if !isequal(ifelse(Finch.and((v3[v25,v24] >= v9[]),(v3[v25,v24] < v10[])),v3[v25,v24],Inf),Inf)
                    v11[v25,v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v25,v24] >= v9[]),(v3[v25,v24] < v10[])),v3[v25,v24],Inf)
                end
            end
        end
        v12 .= 0
        for v26 = 1:v22
            for v27 = 1:v23
                v12[] += !isequal(v11[v27,v26],Inf)
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        return v4,v11,v5,v6,v7,v1,v13,v2,v10,v9,v0,v3,v8
    end
end)

# block kernel 6
# arguments: #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#6837_stored#6839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6837 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#6813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#6785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#6788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#6770_prev#6802 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#6770_prev#6802, ##G_T#6837_stored#6839, #D_frontier#6770, #G_T#6837, #G_nonfill#6813, #G_stored#6840, #bucket#6785, #delta#6768, #hi#6789, #lo#6788, #start#6769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_106646533c0e4cd5815d4544ed30fa72(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v25 = 1:v13
            for v26 = 1:v14
                if !isequal(v0[v26,v25],Inf)
                    v12[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
                end
            end
        end
        return v12,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 7
# arguments: #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#6837 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#6770_stored#6838 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6837_stored#6839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#6840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#6770_prev#6802 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#6813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#6785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#6788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#6841 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#6842 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#6843 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#6770_prev#6802, ##G_T#6837_stored#6839, #D_frontier#6770, #G_T#6837, #G_nonfill#6813, #G_stored#6840, #bucket#6785, #delta#6768, #hi#6789, #lo#6788, #push_pull_condition#6843, #start#6769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2ce5de9c97f642c5b173b5c252268f98(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v14[] <= v15[])
        return v6,v3,v0,v1,v7,v5,v8,v9,v10,v11,v16,v12,v13,v4
    end
end)

# block kernel 8
# arguments: #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#6837 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#6770_prev#6802 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#6837_stored#6839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#6813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#6785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#6788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#6771 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#7230 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#6770_prev#6802, ##G_T#6837_stored#6839, #D_reached#6771, #G_T#6837, #G_nonfill#6813, #G_stored#6840, #bucket#6785, #delta#6768, #hi#6789, #lo#6788, #start#6769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.ShortCircuitScalar{Inf, Float64}()
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_09c14f00896c4e4faea2dc0ac0200982(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= Inf
        for v29 = 1:v15
            for v30 = 1:v17
                v14 .= Inf
                for v31 = 1:v16
                    v14[] <<min>>= (v0[Finch.follow(v31),v29] + v1[v31,v30])
                end
                if !isequal(v14[],Inf)
                    v13[v30,v29] <<min>>= v14[]
                end
            end
        end
        return v2,v3,v13,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 9
# arguments: #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#6770_prev#6802 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#6837_stored#6839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6837 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#6813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#6785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#6788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#6771 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#6770_prev#6802, ##G_T#6837_stored#6839, #D_reached#6771, #G_T#6837, #G_nonfill#6813, #G_stored#6840, #bucket#6785, #delta#6768, #hi#6789, #lo#6788, #start#6769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_fbd7b2aa726346ea84404c0c785bf80f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= Inf
        for v28 = 1:v14
            for v29 = 1:v15
                if !isequal(v0[v29,v28],Inf)
                    for v30 = 1:v17
                        if !isequal((v0[v29,v28] + v1[v30,v29]),Inf)
                            v13[v30,v28] <<min>>= (v0[v29,v28] + v1[v30,v29])
                        end
                    end
                end
            end
        end
        return v2,v3,v13,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1
    end
end)

# block kernel 10
# arguments: #D_reached#6771 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#6788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#6770_prev#6802 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#6837_stored#6839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6837 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#6813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#6785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#6787 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6790 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#6770_prev#6802, ##G_T#6837_stored#6839, #D_frontier#6770, #D_reached#6771, #G_T#6837, #G_nonfill#6813, #G_stored#6840, #bucket#6785, #condition#6790, #delta#6768, #hi#6789, #lo#6788, #start#6769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_8c273ce1cdff4243b81921fae81bf492(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v28,v29)
        v13 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                if !isequal(ifelse(Finch.and(Finch.and((v0[v31,v30] >= v1[]),(v0[v31,v30] < v2[])),!isequal(min(v0[v31,v30],v3[v31,v30]),v3[v31,v30])),v0[v31,v30],Inf),Inf)
                    v13[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v31,v30] >= v1[]),(v0[v31,v30] < v2[])),!isequal(min(v0[v31,v30],v3[v31,v30]),v3[v31,v30])),v0[v31,v30],Inf)
                end
            end
        end
        for v32 = 1:v16
            for v33 = 1:v17
                v3[v33,v32] <<min>>= v0[v33,v32]
            end
        end
        v14 .= 0
        for v34 = 1:v28
            for v35 = 1:v29
                v14[] += !isequal(v13[v35,v34],Inf)
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v14[] > 0)
        return v4,v5,v13,v0,v6,v7,v8,v9,v15,v10,v2,v1,v11,v3,v12
    end
end)

# block kernel 11
# arguments: ##D_frontier#6770_prev#6802 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#6813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#6771 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#6788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#6837_stored#6839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6837 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#6840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#6785 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#6803 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#6814 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#6771_new#6811 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#6771_merged#6812 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#6787 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6790 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#6770_prev#6802, ##G_T#6837_stored#6839, #D_frontier#6770, #D_reached#6771, #G_T#6837, #G_nonfill#6813, #G_stored#6840, #bucket#6785, #condition#6790, #delta#6768, #hi#6789, #lo#6788, #start#6769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v25 = 1
        v34 = 1
        v35 = 1
        v36 = 1
        v37 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_c202dab830304fe9b4ee667da6581d7a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v34,v35,v36,v37,v40,v41)
        v14 .= false
        for v42 = 1:v20
            for v43 = 1:v21
                if !isequal(!isequal(v0[v43,v42],v1[v43,v42]),false)
                    v14[v43,v42] <<Finch.initwrite(false)>>= !isequal(v0[v43,v42],v1[v43,v42])
                end
            end
        end
        for v44 = 1:v34
            for v45 = 1:v35
                if v14[v45,v44]
                    v0[v45,v44] := v1[v45,v44]
                end
            end
        end
        v15 .= false
        for v46 = 1:v34
            for v47 = 1:v35
                if !isequal(v14[v47,v46],false)
                    for v48 = 1:v25
                        if !isequal(Finch.and(v14[v47,v46],v2[v48,v47]),false)
                            v15[v48,v46] |= Finch.and(v14[v47,v46],v2[v48,v47])
                        end
                    end
                end
            end
        end
        v16 .= Inf
        for v49 = 1:v36
            for v50 = 1:v23
                if !isequal(v1[v50,v49],Inf)
                    for v51 = 1:v37
                        if !isequal((ifelse(v15[Finch.follow(v51),v49],0,Inf) + v1[v50,v49] + v3[v51,v50]),Inf)
                            v16[v51,v49] <<min>>= (ifelse(v15[Finch.follow(v51),v49],0,Inf) + v1[v50,v49] + v3[v51,v50])
                        end
                    end
                end
            end
        end
        v17 .= Inf
        for v52 = 1:v36
            for v53 = 1:v37
                if !isequal(ifelse(v15[v53,v52],v16[v53,v52],v4[v53,v52]),Inf)
                    v17[v53,v52] <<Finch.initwrite(Inf)>>= ifelse(v15[v53,v52],v16[v53,v52],v4[v53,v52])
                end
            end
        end
        v1 .= Inf
        for v54 = 1:v40
            for v55 = 1:v41
                if !isequal(ifelse(Finch.and(Finch.and((v17[v55,v54] >= v5[]),(v17[v55,v54] < v6[])),!isequal(min(v17[v55,v54],v7[v55,v54]),v7[v55,v54])),v17[v55,v54],Inf),Inf)
                    v1[v55,v54] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v17[v55,v54] >= v5[]),(v17[v55,v54] < v6[])),!isequal(min(v17[v55,v54],v7[v55,v54]),v7[v55,v54])),v17[v55,v54],Inf)
                end
            end
        end
        for v56 = 1:v40
            for v57 = 1:v41
                v7[v57,v56] <<min>>= v17[v57,v56]
            end
        end
        v18 .= 0
        for v58 = 1:v22
            for v59 = 1:v23
                v18[] += !isequal(v1[v59,v58],Inf)
            end
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v0,v8,v1,v17,v9,v2,v10,v11,v19,v12,v6,v5,v13,v7,v3
    end
end)

# block kernel 12
# arguments: #bucket#6785 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6837_stored#6839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6837 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#6813 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#6840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#6786 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6791 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6837_stored#6839, #G_T#6837, #G_nonfill#6813, #G_stored#6840, #bucket#6785, #condition#6791, #delta#6768, #start#6769, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_d437676a642242e49f688ce07dc5d308(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v0[] += 1
        v9 .= 0
        for v19 = 1:v11
            for v20 = 1:v12
                v9[] += Finch.and((v1[v20,v19] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v20,v19],Inf))
            end
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v4,v5,v6,v7,v0,v10,v3,v2,v1,v8
    end
end)

# block kernel 13
# arguments: #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#6793 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6798 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#6781, #G_L#6778, #bucket#6792, #condition#6798, #delta#6768, #start#6769, D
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
    Finch.@finch_kernel function kernel_eb760346a95046f7a8a0fa00f30caeb8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 14
# arguments: #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#6795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#6794 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6797 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#6770, #G_H#6781, #G_L#6778, #bucket#6792, #condition#6797, #delta#6768, #hi#6796, #lo#6795, #start#6769, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_a80311f4cf464d4f926af732e71ee63f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v19 = 1:v11
            for v20 = 1:v12
                if !isequal(ifelse(Finch.and((v3[v20,v19] >= v6[]),(v3[v20,v19] < v7[])),v3[v20,v19],Inf),Inf)
                    v8[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v20,v19] >= v6[]),(v3[v20,v19] < v7[])),v3[v20,v19],Inf)
                end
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

# block kernel 15
# arguments: #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#6795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#6770_prev#6804 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#6771 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#6794 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6797 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#6778_nonfill#6829 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#6770_prev#6804, ##G_L#6778_nonfill#6829, #D_frontier#6770, #D_reached#6771, #G_H#6781, #G_L#6778, #bucket#6792, #condition#6797, #delta#6768, #hi#6796, #lo#6795, #start#6769, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_64bba77d19764e7e9af8245e4bcac15b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v22,v23,v24,v25)
        v10 .= Inf
        for v28 = 1:v22
            for v29 = 1:v23
                if !isequal(v9[v29,v28],Inf)
                    for v30 = 1:v17
                        if !isequal((v9[v29,v28] + v1[v30,v29]),Inf)
                            v10[v30,v28] <<min>>= (v9[v29,v28] + v1[v30,v29])
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v31 = 1:v24
            for v32 = 1:v25
                if !isequal(ifelse(Finch.and(Finch.and((v10[v32,v31] >= v2[]),(v10[v32,v31] < v3[])),!isequal(min(v10[v32,v31],v4[v32,v31]),v4[v32,v31])),v10[v32,v31],Inf),Inf)
                    v0[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v10[v32,v31] >= v2[]),(v10[v32,v31] < v3[])),!isequal(min(v10[v32,v31],v4[v32,v31]),v4[v32,v31])),v10[v32,v31],Inf)
                end
            end
        end
        for v33 = 1:v24
            for v34 = 1:v25
                v4[v34,v33] <<min>>= v10[v34,v33]
            end
        end
        v11 .= 0
        for v35 = 1:v14
            for v36 = 1:v15
                v11[] += !isequal(v0[v36,v35],Inf)
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        v13 .= false
        for v37 = 1:v16
            for v38 = 1:v17
                if !isequal(!isequal(v1[v38,v37],Inf),false)
                    v13[v38,v37] <<Finch.initwrite(false)>>= !isequal(v1[v38,v37],Inf)
                end
            end
        end
        return v9,v13,v0,v10,v5,v1,v6,v12,v7,v3,v2,v8,v4
    end
end)

# block kernel 16
# arguments: ##D_frontier#6770_prev#6804 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#6778_nonfill#6829 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#6771 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#6795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#6805 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#6830 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#6771_new#6827 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#6771_merged#6828 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#6794 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6797 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#6770_prev#6804, ##G_L#6778_nonfill#6829, #D_frontier#6770, #D_reached#6771, #G_H#6781, #G_L#6778, #bucket#6792, #condition#6797, #delta#6768, #hi#6796, #lo#6795, #start#6769, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v20 = 1
        v21 = 1
        v23 = 1
        v32 = 1
        v33 = 1
        v34 = 1
        v35 = 1
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_418577365c5945b9b5343f1248230415(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v32,v33,v34,v35,v38,v39)
        v12 .= false
        for v40 = 1:v18
            for v41 = 1:v19
                if !isequal(!isequal(v0[v41,v40],v1[v41,v40]),false)
                    v12[v41,v40] <<Finch.initwrite(false)>>= !isequal(v0[v41,v40],v1[v41,v40])
                end
            end
        end
        for v42 = 1:v32
            for v43 = 1:v33
                if v12[v43,v42]
                    v0[v43,v42] := v1[v43,v42]
                end
            end
        end
        v13 .= false
        for v44 = 1:v32
            for v45 = 1:v33
                if !isequal(v12[v45,v44],false)
                    for v46 = 1:v23
                        if !isequal(Finch.and(v12[v45,v44],v2[v46,v45]),false)
                            v13[v46,v44] |= Finch.and(v12[v45,v44],v2[v46,v45])
                        end
                    end
                end
            end
        end
        v14 .= Inf
        for v47 = 1:v34
            for v48 = 1:v21
                if !isequal(v1[v48,v47],Inf)
                    for v49 = 1:v35
                        if !isequal((ifelse(v13[Finch.follow(v49),v47],0,Inf) + v1[v48,v47] + v3[v49,v48]),Inf)
                            v14[v49,v47] <<min>>= (ifelse(v13[Finch.follow(v49),v47],0,Inf) + v1[v48,v47] + v3[v49,v48])
                        end
                    end
                end
            end
        end
        v15 .= Inf
        for v50 = 1:v34
            for v51 = 1:v35
                if !isequal(ifelse(v13[v51,v50],v14[v51,v50],v4[v51,v50]),Inf)
                    v15[v51,v50] <<Finch.initwrite(Inf)>>= ifelse(v13[v51,v50],v14[v51,v50],v4[v51,v50])
                end
            end
        end
        v1 .= Inf
        for v52 = 1:v38
            for v53 = 1:v39
                if !isequal(ifelse(Finch.and(Finch.and((v15[v53,v52] >= v5[]),(v15[v53,v52] < v6[])),!isequal(min(v15[v53,v52],v7[v53,v52]),v7[v53,v52])),v15[v53,v52],Inf),Inf)
                    v1[v53,v52] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v15[v53,v52] >= v5[]),(v15[v53,v52] < v6[])),!isequal(min(v15[v53,v52],v7[v53,v52]),v7[v53,v52])),v15[v53,v52],Inf)
                end
            end
        end
        for v54 = 1:v38
            for v55 = 1:v39
                v7[v55,v54] <<min>>= v15[v55,v54]
            end
        end
        v16 .= 0
        for v56 = 1:v20
            for v57 = 1:v21
                v16[] += !isequal(v1[v57,v56],Inf)
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v0,v2,v1,v15,v8,v3,v9,v17,v10,v6,v5,v11,v7
    end
end)

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#6795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#6771 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#6793 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6798 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#6770_prev#6806, ##D_reached#6771_last#6808, #G_H#6781, #G_L#6778, #bucket#6792, #condition#6798, #delta#6768, #start#6769, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_12c1aaf8b38c47fea94c9b4724a3d282(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19,v20,v21)
        v8 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                if !isequal(ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf),Inf)
                    v8[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf)
                end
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
        return v8,v9,v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 18
# arguments: #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#6770_prev#6806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#6771_last#6808 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6798 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#6778_T#6844 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#6778_T#6844_staged#7661 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#6770_prev#6806, ##D_reached#6771_last#6808, ##G_L#6778_T#6844, #G_H#6781, #G_L#6778, #bucket#6792, #condition#6798, #delta#6768, #start#6769, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_54f19eef4cf74520b3966ed43e9ee5ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v23,v24)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                if !isequal(v0[v26,v25],Inf)
                    v10[v25,v26] <<Finch.initwrite(Inf)>>= v0[v26,v25]
                end
            end
        end
        v9 .= Inf
        for v27 = 1:v23
            for v28 = 1:v24
                if !isequal(v10[v28,v27],Inf)
                    v9[v28,v27] <<Finch.initwrite(Inf)>>= v10[v28,v27]
                end
            end
        end
        return v1,v2,v9,v3,v0,v4,v5,v6,v7,v8
    end
end)

# block kernel 19
# arguments: #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#6778_T#6844_stored#6846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#6770_prev#6806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#6771_last#6808 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#6778_T#6844 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#6778_stored#6847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6798 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#6781_nonfill#6825 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#6778_nonfill#6819 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ###G_L#6778_T#6844_stored#6846, ##D_frontier#6770_prev#6806, ##D_reached#6771_last#6808, ##G_H#6781_nonfill#6825, ##G_L#6778_T#6844, ##G_L#6778_nonfill#6819, ##G_L#6778_stored#6847, #G_H#6781, #G_L#6778, #bucket#6792, #condition#6798, #delta#6768, #start#6769, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_7345bcb60cf745e79507b5e9a07337b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v12 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(!isequal(v0[v31,v30],Inf),false)
                    v12[v31,v30] <<Finch.initwrite(false)>>= !isequal(v0[v31,v30],Inf)
                end
            end
        end
        v13 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                if !isequal(!isequal(v1[v33,v32],Inf),false)
                    v13[v33,v32] <<Finch.initwrite(false)>>= !isequal(v1[v33,v32],Inf)
                end
            end
        end
        return v2,v3,v4,v12,v5,v13,v6,v0,v1,v7,v8,v9,v10,v11
    end
end)

# block kernel 20
# arguments: #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###G_L#6778_T#6844_stored#6846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#6770_prev#6806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#6771_last#6808 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#6781_nonfill#6825 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#6778_T#6844 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#6778_nonfill#6819 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#6778_stored#6847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#6795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#6794 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6797 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#6778_T#6844_stored#6846, ##D_frontier#6770_prev#6806, ##D_reached#6771_last#6808, ##G_H#6781_nonfill#6825, ##G_L#6778_T#6844, ##G_L#6778_nonfill#6819, ##G_L#6778_stored#6847, #D_frontier#6770, #G_H#6781, #G_L#6778, #bucket#6792, #condition#6797, #delta#6768, #hi#6796, #lo#6795, #start#6769, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_6b1e64820bc5491ba990dd8c0f2e58ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v34,v35)
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v15 .= Inf
        for v36 = 1:v18
            for v37 = 1:v19
                if !isequal(ifelse(Finch.and((v3[v37,v36] >= v13[]),(v3[v37,v36] < v14[])),v3[v37,v36],Inf),Inf)
                    v15[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v37,v36] >= v13[]),(v3[v37,v36] < v14[])),v3[v37,v36],Inf)
                end
            end
        end
        v16 .= 0
        for v38 = 1:v34
            for v39 = 1:v35
                v16[] += !isequal(v15[v39,v38],Inf)
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v15,v11,v12,v1,v17,v2,v14,v13,v0,v3
    end
end)

# block kernel 21
# arguments: #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###G_L#6778_T#6844_stored#6846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#6770_prev#6806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#6771_last#6808 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#6781_nonfill#6825 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#6778_T#6844 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#6778_nonfill#6819 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#6778_stored#6847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#6795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#6770_prev#6804 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###G_L#6778_T#6844_stored#6846, ##D_frontier#6770_prev#6804, ##D_frontier#6770_prev#6806, ##D_reached#6771_last#6808, ##G_H#6781_nonfill#6825, ##G_L#6778_T#6844, ##G_L#6778_nonfill#6819, ##G_L#6778_stored#6847, #D_frontier#6770, #G_H#6781, #G_L#6778, #bucket#6792, #delta#6768, #hi#6796, #lo#6795, #start#6769, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_ef7cadc9777a44b997a8dcc30faac7eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(v0[v38,v37],Inf)
                    v16[v38,v37] <<Finch.initwrite(Inf)>>= v0[v38,v37]
                end
            end
        end
        return v1,v16,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 22
# arguments: #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#6778_T#6844 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#6770_stored#6845 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#6778_T#6844_stored#6846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#6778_stored#6847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#6770_prev#6804 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#6770_prev#6806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#6771_last#6808 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#6781_nonfill#6825 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#6778_nonfill#6819 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#6795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#6848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#6849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#6850 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#6778_T#6844_stored#6846, ##D_frontier#6770_prev#6804, ##D_frontier#6770_prev#6806, ##D_reached#6771_last#6808, ##G_H#6781_nonfill#6825, ##G_L#6778_T#6844, ##G_L#6778_nonfill#6819, ##G_L#6778_stored#6847, #D_frontier#6770, #G_H#6781, #G_L#6778, #bucket#6792, #delta#6768, #hi#6796, #lo#6795, #push_pull_condition#6850, #start#6769, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_171708c9dc9245c7b14fca709fd7b8ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v3,v6,v7,v8,v9,v1,v10,v5,v0,v11,v4,v12,v13,v14,v15,v20,v16,v17
    end
end)

# block kernel 23
# arguments: #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#6778_T#6844 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#6778_T#6844_stored#6846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#6770_prev#6804 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#6770_prev#6806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#6771_last#6808 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#6781_nonfill#6825 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#6778_nonfill#6819 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#6778_stored#6847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#6795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#6771 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#8014 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_L#6778_T#6844_stored#6846, ##D_frontier#6770_prev#6804, ##D_frontier#6770_prev#6806, ##D_reached#6771_last#6808, ##G_H#6781_nonfill#6825, ##G_L#6778_T#6844, ##G_L#6778_nonfill#6819, ##G_L#6778_stored#6847, #D_reached#6771, #G_H#6781, #G_L#6778, #bucket#6792, #delta#6768, #hi#6796, #lo#6795, #start#6769, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.ShortCircuitScalar{Inf, Float64}()
        v19 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_64b8344bba02428e81f536fb77682c33(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= Inf
        for v41 = 1:v19
            for v42 = 1:v21
                v18 .= Inf
                for v43 = 1:v20
                    v18[] <<min>>= (v0[Finch.follow(v43),v41] + v1[v43,v42])
                end
                if !isequal(v18[],Inf)
                    v17[v42,v41] <<min>>= v18[]
                end
            end
        end
        return v2,v3,v4,v5,v6,v1,v7,v8,v17,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 24
# arguments: #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#6778_T#6844_stored#6846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#6770_prev#6804 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#6770_prev#6806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#6771_last#6808 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#6781_nonfill#6825 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#6778_T#6844 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#6778_nonfill#6819 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#6778_stored#6847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#6795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#6771 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###G_L#6778_T#6844_stored#6846, ##D_frontier#6770_prev#6804, ##D_frontier#6770_prev#6806, ##D_reached#6771_last#6808, ##G_H#6781_nonfill#6825, ##G_L#6778_T#6844, ##G_L#6778_nonfill#6819, ##G_L#6778_stored#6847, #D_reached#6771, #G_H#6781, #G_L#6778, #bucket#6792, #delta#6768, #hi#6796, #lo#6795, #start#6769, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_20b8b39bdc314a0dba12dcc6c0f1709d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v17 .= Inf
        for v40 = 1:v18
            for v41 = 1:v19
                if !isequal(v0[v41,v40],Inf)
                    for v42 = 1:v21
                        if !isequal((v0[v41,v40] + v1[v42,v41]),Inf)
                            v17[v42,v40] <<min>>= (v0[v41,v40] + v1[v42,v41])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v17,v10,v1,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 25
# arguments: #D_reached#6771 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#6795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###G_L#6778_T#6844_stored#6846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#6770_prev#6804 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#6770_prev#6806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#6771_last#6808 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#6781_nonfill#6825 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#6778_T#6844 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#6778_nonfill#6819 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#6778_stored#6847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#6794 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6797 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#6778_T#6844_stored#6846, ##D_frontier#6770_prev#6804, ##D_frontier#6770_prev#6806, ##D_reached#6771_last#6808, ##G_H#6781_nonfill#6825, ##G_L#6778_T#6844, ##G_L#6778_nonfill#6819, ##G_L#6778_stored#6847, #D_frontier#6770, #D_reached#6771, #G_H#6781, #G_L#6778, #bucket#6792, #condition#6797, #delta#6768, #hi#6796, #lo#6795, #start#6769, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_0dca26f7f04c470faaf430044339b1ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v40,v41)
        v17 .= Inf
        for v42 = 1:v20
            for v43 = 1:v21
                if !isequal(ifelse(Finch.and(Finch.and((v0[v43,v42] >= v1[]),(v0[v43,v42] < v2[])),!isequal(min(v0[v43,v42],v3[v43,v42]),v3[v43,v42])),v0[v43,v42],Inf),Inf)
                    v17[v43,v42] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v43,v42] >= v1[]),(v0[v43,v42] < v2[])),!isequal(min(v0[v43,v42],v3[v43,v42]),v3[v43,v42])),v0[v43,v42],Inf)
                end
            end
        end
        for v44 = 1:v20
            for v45 = 1:v21
                v3[v45,v44] <<min>>= v0[v45,v44]
            end
        end
        v18 .= 0
        for v46 = 1:v40
            for v47 = 1:v41
                v18[] += !isequal(v17[v47,v46],Inf)
            end
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v11,v17,v0,v12,v13,v14,v19,v15,v2,v1,v16,v3
    end
end)

# block kernel 26
# arguments: ##D_frontier#6770_prev#6804 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#6778_nonfill#6819 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#6771 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#6795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###G_L#6778_T#6844_stored#6846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#6770_prev#6806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#6771_last#6808 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#6781_nonfill#6825 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#6778_T#6844 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#6778_stored#6847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#6805 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#6820 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#6771_new#6817 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#6771_merged#6818 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#6794 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6797 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#6778_T#6844_stored#6846, ##D_frontier#6770_prev#6804, ##D_frontier#6770_prev#6806, ##D_reached#6771_last#6808, ##G_H#6781_nonfill#6825, ##G_L#6778_T#6844, ##G_L#6778_nonfill#6819, ##G_L#6778_stored#6847, #D_frontier#6770, #D_reached#6771, #G_H#6781, #G_L#6778, #bucket#6792, #condition#6797, #delta#6768, #hi#6796, #lo#6795, #start#6769, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v25 = 1
        v26 = 1
        v27 = 1
        v29 = 1
        v46 = 1
        v47 = 1
        v48 = 1
        v49 = 1
        v52 = 1
        v53 = 1
    Finch.@finch_kernel function kernel_4f52092dab014768a03507d2137b4166(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v29,v46,v47,v48,v49,v52,v53)
        v18 .= false
        for v54 = 1:v24
            for v55 = 1:v25
                if !isequal(!isequal(v0[v55,v54],v1[v55,v54]),false)
                    v18[v55,v54] <<Finch.initwrite(false)>>= !isequal(v0[v55,v54],v1[v55,v54])
                end
            end
        end
        for v56 = 1:v46
            for v57 = 1:v47
                if v18[v57,v56]
                    v0[v57,v56] := v1[v57,v56]
                end
            end
        end
        v19 .= false
        for v58 = 1:v46
            for v59 = 1:v47
                if !isequal(v18[v59,v58],false)
                    for v60 = 1:v29
                        if !isequal(Finch.and(v18[v59,v58],v2[v60,v59]),false)
                            v19[v60,v58] |= Finch.and(v18[v59,v58],v2[v60,v59])
                        end
                    end
                end
            end
        end
        v20 .= Inf
        for v61 = 1:v48
            for v62 = 1:v27
                if !isequal(v1[v62,v61],Inf)
                    for v63 = 1:v49
                        if !isequal((ifelse(v19[Finch.follow(v63),v61],0,Inf) + v1[v62,v61] + v3[v63,v62]),Inf)
                            v20[v63,v61] <<min>>= (ifelse(v19[Finch.follow(v63),v61],0,Inf) + v1[v62,v61] + v3[v63,v62])
                        end
                    end
                end
            end
        end
        v21 .= Inf
        for v64 = 1:v48
            for v65 = 1:v49
                if !isequal(ifelse(v19[v65,v64],v20[v65,v64],v4[v65,v64]),Inf)
                    v21[v65,v64] <<Finch.initwrite(Inf)>>= ifelse(v19[v65,v64],v20[v65,v64],v4[v65,v64])
                end
            end
        end
        v1 .= Inf
        for v66 = 1:v52
            for v67 = 1:v53
                if !isequal(ifelse(Finch.and(Finch.and((v21[v67,v66] >= v5[]),(v21[v67,v66] < v6[])),!isequal(min(v21[v67,v66],v7[v67,v66]),v7[v67,v66])),v21[v67,v66],Inf),Inf)
                    v1[v67,v66] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v21[v67,v66] >= v5[]),(v21[v67,v66] < v6[])),!isequal(min(v21[v67,v66],v7[v67,v66]),v7[v67,v66])),v21[v67,v66],Inf)
                end
            end
        end
        for v68 = 1:v52
            for v69 = 1:v53
                v7[v69,v68] <<min>>= v21[v69,v68]
            end
        end
        v22 .= 0
        for v70 = 1:v26
            for v71 = 1:v27
                v22[] += !isequal(v1[v71,v70],Inf)
            end
        end
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v22[] > 0)
        return v8,v0,v9,v10,v11,v12,v2,v13,v1,v21,v14,v3,v15,v23,v16,v6,v5,v17,v7
    end
end)

# block kernel 27
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#6795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#6796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#6770_prev#6806 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#6781_nonfill#6825 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#6781 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#6771_last#6808 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#6792 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#6769 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#6768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#6778_T#6844_stored#6846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#6778_T#6844 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#6778_nonfill#6819 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#6778_stored#6847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#6778 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#6770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#6807 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#6826 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#6771_new#6823 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#6771_merged#6824 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#6793 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#6798 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#6778_T#6844_stored#6846, ##D_frontier#6770_prev#6806, ##D_reached#6771_last#6808, ##G_H#6781_nonfill#6825, ##G_L#6778_T#6844, ##G_L#6778_nonfill#6819, ##G_L#6778_stored#6847, #G_H#6781, #G_L#6778, #bucket#6792, #condition#6798, #delta#6768, #start#6769, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v23 = 1
        v24 = 1
        v25 = 1
        v27 = 1
        v39 = 1
        v40 = 1
        v41 = 1
        v42 = 1
        v43 = 1
        v46 = 1
        v47 = 1
    Finch.@finch_kernel function kernel_6d61ab6f69a844b78537295599f4d47e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27,v39,v40,v41,v42,v43,v46,v47)
        v15 .= Inf
        for v48 = 1:v22
            for v49 = 1:v23
                if !isequal(ifelse(Finch.and((v0[v49,v48] >= v1[]),(v0[v49,v48] < v2[])),v0[v49,v48],Inf),Inf)
                    v15[v49,v48] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v49,v48] >= v1[]),(v0[v49,v48] < v2[])),v0[v49,v48],Inf)
                end
            end
        end
        v16 .= false
        for v50 = 1:v24
            for v51 = 1:v25
                if !isequal(!isequal(v3[v51,v50],v15[v51,v50]),false)
                    v16[v51,v50] <<Finch.initwrite(false)>>= !isequal(v3[v51,v50],v15[v51,v50])
                end
            end
        end
        for v52 = 1:v40
            for v53 = 1:v41
                if v16[v53,v52]
                    v3[v53,v52] := v15[v53,v52]
                end
            end
        end
        v17 .= false
        for v54 = 1:v40
            for v55 = 1:v41
                if !isequal(v16[v55,v54],false)
                    for v56 = 1:v27
                        if !isequal(Finch.and(v16[v55,v54],v4[v56,v55]),false)
                            v17[v56,v54] |= Finch.and(v16[v55,v54],v4[v56,v55])
                        end
                    end
                end
            end
        end
        v18 .= Inf
        for v57 = 1:v42
            for v58 = 1:v39
                if !isequal(v15[v58,v57],Inf)
                    for v59 = 1:v43
                        if !isequal((ifelse(v17[Finch.follow(v59),v57],0,Inf) + v15[v58,v57] + v5[v59,v58]),Inf)
                            v18[v59,v57] <<min>>= (ifelse(v17[Finch.follow(v59),v57],0,Inf) + v15[v58,v57] + v5[v59,v58])
                        end
                    end
                end
            end
        end
        v19 .= Inf
        for v60 = 1:v42
            for v61 = 1:v43
                if !isequal(ifelse(v17[v61,v60],v18[v61,v60],v6[v61,v60]),Inf)
                    v19[v61,v60] <<Finch.initwrite(Inf)>>= ifelse(v17[v61,v60],v18[v61,v60],v6[v61,v60])
                end
            end
        end
        for v62 = 1:v46
            for v63 = 1:v47
                v0[v63,v62] <<min>>= v19[v63,v62]
            end
        end
        v7[] += 1
        v20 .= 0
        for v64 = 1:v22
            for v65 = 1:v23
                v20[] += Finch.and((v0[v65,v64] >= (v8[] + (v7[] * v9[]))),!isequal(v0[v65,v64],Inf))
            end
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > 0)
        return v10,v3,v19,v4,v11,v12,v13,v5,v14,v7,v21,v9,v8,v0
    end
end)

# block kernel 28
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#6880 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#6880, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_054d2913c8384a9d9eeb653ba66afb5d(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 29
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#6809 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#6809, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = 1
        v5 = 1
        v7 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_bc1d639623684b59b24e0e15b8bbd27b(v0,v1,v2,v3,v4,v5,v7,v10,v11)
        v2 .= Inf
        for v12 = 1:v4
            for v13 = 1:v5
                v2[v13,v12] <<Finch.initwrite(Inf)>>= v0[v13,v12]
            end
        end
        v3 .= Inf
        for v14 = 1:v4
            for v15 = 1:v5
                if !isequal(v0[v15,v14],Inf)
                    for v16 = 1:v7
                        v3[v16,v14] <<min>>= (v0[v15,v14] + v1[v16,v15])
                    end
                end
            end
        end
        for v17 = 1:v10
            for v18 = 1:v11
                v0[v18,v17] <<min>>= v3[v18,v17]
            end
        end
        return v2,v0,v3,v1
    end
end)

# block kernel 30
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#6809 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#6851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#6851_staged#8326 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#6809, #G_T#6851, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_c95e96a9b958496fada1e2725b9f0eef(v0,v1,v2,v3,v4,v5,v6,v7,v16,v17)
        v5 .= Inf
        for v18 = 1:v6
            for v19 = 1:v7
                if !isequal(v0[v19,v18],Inf)
                    v5[v18,v19] <<Finch.initwrite(Inf)>>= v0[v19,v18]
                end
            end
        end
        v4 .= Inf
        for v20 = 1:v16
            for v21 = 1:v17
                if !isequal(v5[v21,v20],Inf)
                    v4[v21,v20] <<Finch.initwrite(Inf)>>= v5[v21,v20]
                end
            end
        end
        return v1,v4,v2,v3,v0
    end
end)

# block kernel 31
# arguments: ##G_T#6851_stored#6853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#6809 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#6851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#6854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#6867 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6851_stored#6853, #D_prev#6809, #G_T#6851, #G_stored#6854, #changed#6867, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_74344561e6334e7ca6d83e750654e4db(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v7,v4,v5,v6
    end
end)

# block kernel 32
# arguments: #D_prev#6809 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#6851_stored#6853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#6854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#6809_prev#6868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#6876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#6810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#6809_prev#6868, ##G_T#6851_stored#6853, #D_new_prev#6876, #D_prev#6809, #G_T#6851, #G_stored#6854, #active#6810, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v12 = 1
        v13 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_f3263807765a4edd9bf3387df6892b7d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v24,v25)
        v7 .= Inf
        for v26 = 1:v10
            for v27 = 1:v11
                v7[v27,v26] <<Finch.initwrite(Inf)>>= v0[v27,v26]
            end
        end
        v8 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                v8[v29,v28] <<Finch.initwrite(Inf)>>= v1[v29,v28]
            end
        end
        v9 .= Inf
        for v30 = 1:v10
            for v31 = 1:v11
                if !isequal(ifelse(!isequal(v0[v31,v30],v2[v31,v30]),v2[v31,v30],Inf),Inf)
                    v9[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31,v30],v2[v31,v30]),v2[v31,v30],Inf)
                end
            end
        end
        for v32 = 1:v24
            for v33 = 1:v25
                if !isequal(v9[v33,v32],Inf)
                    v0[v33,v32] := v2[v33,v32]
                end
            end
        end
        return v7,v3,v8,v0,v4,v5,v9,v2,v6
    end
end)

# block kernel 33
# arguments: #active#6810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#6851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#6810_stored#6852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#6851_stored#6853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#6854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#6809_prev#6868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#6876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#6809 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#6855 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#6856 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#6857 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#6809_prev#6868, ##G_T#6851_stored#6853, #D_new_prev#6876, #D_prev#6809, #G_T#6851, #G_stored#6854, #active#6810, #push_pull_condition#6857, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d348e18c01514128bd9ec6351e54e4e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v10[] <= v11[])
        return v6,v3,v7,v8,v1,v5,v0,v12,v9,v4
    end
end)

# block kernel 34
# arguments: #active#6810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#6851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#6809_prev#6868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#6851_stored#6853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#6876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#6809 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#6854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#8465 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#6809_prev#6868, ##G_T#6851_stored#6853, #D_new_prev#6876, #D_prev#6809, #G_T#6851, #G_stored#6854, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.ShortCircuitScalar{Inf, Float64}()
        v11 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_c2146a7371a4412491912056e1abf6d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= Inf
        for v27 = 1:v11
            for v28 = 1:v13
                v10 .= Inf
                for v29 = 1:v12
                    v10[] <<min>>= (v0[Finch.follow(v29),v27] + v1[v29,v28])
                end
                v9[v28,v27] <<min>>= v10[]
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v9,v8
    end
end)

# block kernel 35
# arguments: #active#6810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#6809_prev#6868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#6851_stored#6853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#6876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#6809 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#6851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#6854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#6809_prev#6868, ##G_T#6851_stored#6853, #D_new_prev#6876, #D_prev#6809, #G_T#6851, #G_stored#6854, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_e8053e76a6d5416c90678d63bb69256c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v9 .= Inf
        for v26 = 1:v10
            for v27 = 1:v11
                if !isequal(v0[v27,v26],Inf)
                    for v28 = 1:v13
                        v9[v28,v26] <<min>>= (v0[v27,v26] + v1[v28,v27])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v1
    end
end)

# block kernel 36
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#6809 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#6809_prev#6868 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#6876 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#6851_stored#6853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#6851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#6854 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#6809_changed#6871 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#6875 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#6879 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#6867 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#6851_stored#6853, #D_prev#6809, #G_T#6851, #G_stored#6854, #changed#6867, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_d266d698ad4f4f3ebaeea7cc2372a341(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v27 = 1:v15
            for v28 = 1:v16
                v0[v28,v27] <<min>>= v1[v28,v27]
            end
        end
        v9 .= false
        for v29 = 1:v17
            for v30 = 1:v18
                v9[] |= !isequal(v2[v30,v29],v3[v30,v29])
            end
        end
        v10 .= false
        for v31 = 1:v13
            for v32 = 1:v14
                v10[] |= !isequal(v0[v32,v31],v2[v32,v31])
            end
        end
        v11 .= false
        for v33 = 1:v15
            for v34 = 1:v16
                v11[] |= !isequal(v1[v34,v33],v4[v34,v33])
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= Finch.or(Finch.or(v9[],v10[]),v11[])
        return v5,v2,v6,v7,v12,v0,v1,v8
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
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(Inf, fill(Float64(Inf), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))
glam_alloc_9(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1, 1)))
glam_alloc_10(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_10 = glam_pool(typeof(glam_alloc_10(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_6800, _condition_6801, _total_6772, _count_6773, _delta_6768, _start_6769, _ok_6784, _condition_6799, _bucket_6785, _remaining_6786, _condition_6791, __G_T_6837_found_6858, _G_T_6837, __G_T_6837_staged_7011, _G_stored_6840, __G_T_6837_stored_6839, _G_nonfill_6813, _lo_6788, _hi_6789, _D_frontier_6770, _count_6787, _condition_6790, __D_frontier_6770_prev_6802, __D_frontier_6770_stored_6838, _push_pull_cost_6841, _push_pull_cost_6842, _push_pull_condition_6843, _D_reached_6771, _short_circuit_7230, _active_6803, _active_result_6814, __D_reached_6771_new_6811, __D_reached_6771_merged_6812, _G_L_6778, _G_H_6781, _bucket_6792, _remaining_6793, _condition_6798, _lo_6795, _hi_6796, _count_6794, _condition_6797, __D_frontier_6770_prev_6804, __G_L_6778_nonfill_6829, _active_6805, _active_result_6830, __D_reached_6771_new_6827, __D_reached_6771_merged_6828, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, ___G_L_6778_T_6844_found_6861, __G_L_6778_T_6844, ___G_L_6778_T_6844_staged_7661, __G_L_6778_stored_6847, ___G_L_6778_T_6844_stored_6846, __G_H_6781_nonfill_6825, __G_L_6778_nonfill_6819, __D_frontier_6770_stored_6845, _push_pull_cost_6848, _push_pull_cost_6849, _push_pull_condition_6850, _short_circuit_8014, _active_result_6820, __D_reached_6771_new_6817, __D_reached_6771_merged_6818, _active_6807, _active_result_6826, __D_reached_6771_new_6823, __D_reached_6771_merged_6824, _changed_6880, _D_prev_6809, D_new, __G_T_6851_found_6864, _G_T_6851, __G_T_6851_staged_8326, _G_stored_6854, __G_T_6851_stored_6853, _changed_6867, __D_prev_6809_prev_6868, _D_new_prev_6876, _active_6810, __active_6810_stored_6852, _push_pull_cost_6855, _push_pull_cost_6856, _push_pull_condition_6857, _short_circuit_8465, __D_prev_6809_changed_6871, _D_changed_6875, _D_new_changed_6879
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_6800 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_6801 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_6801, D, G, ) = kernel_289933ca1fda4a7a8c430d3af78e3307(S, G, D, _ok_6800, _condition_6801, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_6800 = glam_release!(_ok_6800, glam_args)
    if _condition_6801[]
        _condition_6801 = glam_release!(_condition_6801, glam_args)
        _total_6772 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_6773 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _delta_6768 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_6769 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _ok_6784 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_6799 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_6799, _delta_6768, _start_6769, D, G, ) = kernel_e4a1247e796f4a9198f3d6cf963c4833(G, D, _total_6772, _count_6773, _delta_6768, _start_6769, _ok_6784, _condition_6799, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1))
        _count_6773 = glam_release!(_count_6773, glam_args)
        _ok_6784 = glam_release!(_ok_6784, glam_args)
        _total_6772 = glam_release!(_total_6772, glam_args)
        if _condition_6799[]
            _condition_6799 = glam_release!(_condition_6799, glam_args)
            _bucket_6785 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_6786 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_6791 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_6785, _condition_6791, _delta_6768, _start_6769, D, G, ) = kernel_9aebb883c9b74fd8b206cc0bfcfa468c(_delta_6768, _start_6769, D, G, _bucket_6785, _remaining_6786, _condition_6791)
            _remaining_6786 = glam_release!(_remaining_6786, glam_args)
            __G_T_6837_found_6858 = glam_has_transpose(G, (1, 0,))
            if __G_T_6837_found_6858[]
                __G_T_6837_found_6858 = glam_release!(__G_T_6837_found_6858, glam_args)
                _G_T_6837 = glam_transpose(G, (1, 0,))
            else
                __G_T_6837_found_6858 = glam_release!(__G_T_6837_found_6858, glam_args)
                _G_T_6837 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_6837_staged_7011 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 1), finch_size(G, 0), ))
                (_G_T_6837, _bucket_6785, _condition_6791, _delta_6768, _start_6769, D, G, ) = kernel_c3e775bddbe145d780a49359fec6b44c(G, _bucket_6785, _condition_6791, _delta_6768, _start_6769, D, _G_T_6837, __G_T_6837_staged_7011, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_6837_staged_7011, 0), finch_size(__G_T_6837_staged_7011, 1))
                __G_T_6837_staged_7011 = glam_release!(__G_T_6837_staged_7011, glam_args)
            end
            _G_stored_6840 = glam_dimension_size(G, 1)
            __G_T_6837_stored_6839 = glam_dimension_size(_G_T_6837, 1)
            _G_nonfill_6813 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            (__G_T_6837_stored_6839, _G_T_6837, _G_nonfill_6813, _G_stored_6840, _bucket_6785, _condition_6791, _delta_6768, _start_6769, D, G, ) = kernel_25fc28211e7a46c1b60eaedbf1254eab(G, __G_T_6837_stored_6839, _G_T_6837, _G_stored_6840, _bucket_6785, _condition_6791, _delta_6768, _start_6769, D, _G_nonfill_6813, finch_size(G, 0), finch_size(G, 1))
            while _condition_6791[]
                _condition_6791 = glam_release!(_condition_6791, glam_args)
                _lo_6788 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_6789 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_6770 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _count_6787 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_6790 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_6837_stored_6839, _D_frontier_6770, _G_T_6837, _G_nonfill_6813, _G_stored_6840, _bucket_6785, _condition_6790, _delta_6768, _hi_6789, _lo_6788, _start_6769, D, G, ) = kernel_7b965bdfa3974eca876c0f6b1f6a9dea(_start_6769, _bucket_6785, _delta_6768, D, __G_T_6837_stored_6839, _G_T_6837, _G_nonfill_6813, _G_stored_6840, G, _lo_6788, _hi_6789, _D_frontier_6770, _count_6787, _condition_6790, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1))
                _count_6787 = glam_release!(_count_6787, glam_args)
                while _condition_6790[]
                    _condition_6790 = glam_release!(_condition_6790, glam_args)
                    __D_frontier_6770_prev_6802 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1), ))
                    (__D_frontier_6770_prev_6802, __G_T_6837_stored_6839, _D_frontier_6770, _G_T_6837, _G_nonfill_6813, _G_stored_6840, _bucket_6785, _delta_6768, _hi_6789, _lo_6788, _start_6769, D, G, ) = kernel_106646533c0e4cd5815d4544ed30fa72(_D_frontier_6770, __G_T_6837_stored_6839, _G_T_6837, _G_nonfill_6813, _G_stored_6840, _bucket_6785, _delta_6768, _hi_6789, _lo_6788, _start_6769, D, G, __D_frontier_6770_prev_6802, finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1))
                    __D_frontier_6770_stored_6838 = glam_dimension_size(_D_frontier_6770, 1)
                    _push_pull_cost_6841 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_6842 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_6843 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_6770_prev_6802, __G_T_6837_stored_6839, _D_frontier_6770, _G_T_6837, _G_nonfill_6813, _G_stored_6840, _bucket_6785, _delta_6768, _hi_6789, _lo_6788, _push_pull_condition_6843, _start_6769, D, G, ) = kernel_2ce5de9c97f642c5b173b5c252268f98(_D_frontier_6770, _G_T_6837, __D_frontier_6770_stored_6838, __G_T_6837_stored_6839, G, _G_stored_6840, __D_frontier_6770_prev_6802, _G_nonfill_6813, _bucket_6785, _delta_6768, _hi_6789, _lo_6788, _start_6769, D, _push_pull_cost_6841, _push_pull_cost_6842, _push_pull_condition_6843)
                    __D_frontier_6770_stored_6838 = glam_release!(__D_frontier_6770_stored_6838, glam_args)
                    _push_pull_cost_6841 = glam_release!(_push_pull_cost_6841, glam_args)
                    _push_pull_cost_6842 = glam_release!(_push_pull_cost_6842, glam_args)
                    if _push_pull_condition_6843[]
                        _push_pull_condition_6843 = glam_release!(_push_pull_condition_6843, glam_args)
                        _D_reached_6771 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_6770, 0), finch_size(_G_T_6837, 0), ))
                        _short_circuit_7230 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_6770_prev_6802, __G_T_6837_stored_6839, _D_reached_6771, _G_T_6837, _G_nonfill_6813, _G_stored_6840, _bucket_6785, _delta_6768, _hi_6789, _lo_6788, _start_6769, D, G, ) = kernel_09c14f00896c4e4faea2dc0ac0200982(_D_frontier_6770, _G_T_6837, __D_frontier_6770_prev_6802, __G_T_6837_stored_6839, _G_nonfill_6813, _G_stored_6840, _bucket_6785, _delta_6768, _hi_6789, _lo_6788, _start_6769, D, G, _D_reached_6771, _short_circuit_7230, finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1), finch_size(_G_T_6837, 0))
                        _D_frontier_6770 = glam_release!(_D_frontier_6770, glam_args)
                        _short_circuit_7230 = glam_release!(_short_circuit_7230, glam_args)
                    else
                        _push_pull_condition_6843 = glam_release!(_push_pull_condition_6843, glam_args)
                        _D_reached_6771 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_6770, 0), finch_size(G, 1), ))
                        (__D_frontier_6770_prev_6802, __G_T_6837_stored_6839, _D_reached_6771, _G_T_6837, _G_nonfill_6813, _G_stored_6840, _bucket_6785, _delta_6768, _hi_6789, _lo_6788, _start_6769, D, G, ) = kernel_fbd7b2aa726346ea84404c0c785bf80f(_D_frontier_6770, G, __D_frontier_6770_prev_6802, __G_T_6837_stored_6839, _G_T_6837, _G_nonfill_6813, _G_stored_6840, _bucket_6785, _delta_6768, _hi_6789, _lo_6788, _start_6769, D, _D_reached_6771, finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1), finch_size(G, 1))
                        _D_frontier_6770 = glam_release!(_D_frontier_6770, glam_args)
                    end
                    _D_frontier_6770 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_reached_6771, 0), finch_size(_D_reached_6771, 1), ))
                    _count_6787 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_6790 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_6770_prev_6802, __G_T_6837_stored_6839, _D_frontier_6770, _D_reached_6771, _G_T_6837, _G_nonfill_6813, _G_stored_6840, _bucket_6785, _condition_6790, _delta_6768, _hi_6789, _lo_6788, _start_6769, D, G, ) = kernel_8c273ce1cdff4243b81921fae81bf492(_D_reached_6771, _lo_6788, _hi_6789, D, __D_frontier_6770_prev_6802, __G_T_6837_stored_6839, _G_T_6837, _G_nonfill_6813, _G_stored_6840, _bucket_6785, _delta_6768, _start_6769, G, _D_frontier_6770, _count_6787, _condition_6790, finch_size(_D_reached_6771, 0), finch_size(_D_reached_6771, 1), finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1))
                    _count_6787 = glam_release!(_count_6787, glam_args)
                    while _condition_6790[]
                        _condition_6790 = glam_release!(_condition_6790, glam_args)
                        _active_6803 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_6770_prev_6802, 0), finch_size(__D_frontier_6770_prev_6802, 1), ))
                        _active_result_6814 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_6770_prev_6802, 0), finch_size(__D_frontier_6770_prev_6802, 1), ))
                        __D_reached_6771_new_6811 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_6770_prev_6802, 0), finch_size(__D_frontier_6770_prev_6802, 1), ))
                        __D_reached_6771_merged_6812 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_6770_prev_6802, 0), finch_size(__D_frontier_6770_prev_6802, 1), ))
                        _count_6787 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_6790 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_6771, glam_args)
                        (__D_frontier_6770_prev_6802, __G_T_6837_stored_6839, _D_frontier_6770, _D_reached_6771, _G_T_6837, _G_nonfill_6813, _G_stored_6840, _bucket_6785, _condition_6790, _delta_6768, _hi_6789, _lo_6788, _start_6769, D, G, ) = kernel_c202dab830304fe9b4ee667da6581d7a(__D_frontier_6770_prev_6802, _D_frontier_6770, _G_nonfill_6813, G, _D_reached_6771, _lo_6788, _hi_6789, D, __G_T_6837_stored_6839, _G_T_6837, _G_stored_6840, _bucket_6785, _delta_6768, _start_6769, _active_6803, _active_result_6814, __D_reached_6771_new_6811, __D_reached_6771_merged_6812, _count_6787, _condition_6790, finch_size(__D_frontier_6770_prev_6802, 0), finch_size(__D_frontier_6770_prev_6802, 1), finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1), finch_size(_G_nonfill_6813, 1), finch_size(_active_6803, 0), finch_size(_active_6803, 1), finch_size(_active_result_6814, 0), finch_size(_active_result_6814, 1), finch_size(__D_reached_6771_merged_6812, 0), finch_size(__D_reached_6771_merged_6812, 1))
                        __D_reached_6771_new_6811 = glam_release!(__D_reached_6771_new_6811, glam_args)
                        _active_6803 = glam_release!(_active_6803, glam_args)
                        _active_result_6814 = glam_release!(_active_result_6814, glam_args)
                        _count_6787 = glam_release!(_count_6787, glam_args)
                    end
                    _condition_6790 = glam_release!(_condition_6790, glam_args)
                    break
                end
                _condition_6790 = glam_release!(_condition_6790, glam_args)
                _remaining_6786 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_6791 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_6837_stored_6839, _G_T_6837, _G_nonfill_6813, _G_stored_6840, _bucket_6785, _condition_6791, _delta_6768, _start_6769, D, G, ) = kernel_d437676a642242e49f688ce07dc5d308(_bucket_6785, D, _start_6769, _delta_6768, __G_T_6837_stored_6839, _G_T_6837, _G_nonfill_6813, _G_stored_6840, G, _remaining_6786, _condition_6791, finch_size(D, 0), finch_size(D, 1))
                _D_frontier_6770 = glam_release!(_D_frontier_6770, glam_args)
                _hi_6789 = glam_release!(_hi_6789, glam_args)
                _lo_6788 = glam_release!(_lo_6788, glam_args)
                _remaining_6786 = glam_release!(_remaining_6786, glam_args)
            end
            _condition_6791 = glam_release!(_condition_6791, glam_args)
            __G_T_6837_stored_6839 = glam_release!(__G_T_6837_stored_6839, glam_args)
            _G_T_6837 = glam_release!(_G_T_6837, glam_args)
            _G_nonfill_6813 = glam_release!(_G_nonfill_6813, glam_args)
            _G_stored_6840 = glam_release!(_G_stored_6840, glam_args)
            _bucket_6785 = glam_release!(_bucket_6785, glam_args)
            _delta_6768 = glam_release!(_delta_6768, glam_args)
            _start_6769 = glam_release!(_start_6769, glam_args)
        else
            _condition_6799 = glam_release!(_condition_6799, glam_args)
            _G_L_6778 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_6781 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_6792 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_6793 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_6798 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_6781, _G_L_6778, _bucket_6792, _condition_6798, _delta_6768, _start_6769, D, ) = kernel_eb760346a95046f7a8a0fa00f30caeb8(_delta_6768, G, _start_6769, D, _G_L_6778, _G_H_6781, _bucket_6792, _remaining_6793, _condition_6798, finch_size(G, 0), finch_size(G, 1))
            _remaining_6793 = glam_release!(_remaining_6793, glam_args)
            while _condition_6798[]
                _condition_6798 = glam_release!(_condition_6798, glam_args)
                _lo_6795 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_6796 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_6770 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _count_6794 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_6797 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_6770, _G_H_6781, _G_L_6778, _bucket_6792, _condition_6797, _delta_6768, _hi_6796, _lo_6795, _start_6769, D, ) = kernel_a80311f4cf464d4f926af732e71ee63f(_start_6769, _bucket_6792, _delta_6768, D, _G_H_6781, _G_L_6778, _lo_6795, _hi_6796, _D_frontier_6770, _count_6794, _condition_6797, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1))
                _count_6794 = glam_release!(_count_6794, glam_args)
                while _condition_6797[]
                    _condition_6797 = glam_release!(_condition_6797, glam_args)
                    __D_frontier_6770_prev_6804 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1), ))
                    _D_reached_6771 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1), ))
                    _count_6794 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_6797 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __G_L_6778_nonfill_6829 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_6778, 0), finch_size(_D_frontier_6770, 1), ))
                    __D_frontier_6770_prev_6804, _D_frontier_6770 = _D_frontier_6770, __D_frontier_6770_prev_6804
                    (__D_frontier_6770_prev_6804, __G_L_6778_nonfill_6829, _D_frontier_6770, _D_reached_6771, _G_H_6781, _G_L_6778, _bucket_6792, _condition_6797, _delta_6768, _hi_6796, _lo_6795, _start_6769, D, ) = kernel_64bba77d19764e7e9af8245e4bcac15b(_D_frontier_6770, _G_L_6778, _lo_6795, _hi_6796, D, _G_H_6781, _bucket_6792, _delta_6768, _start_6769, __D_frontier_6770_prev_6804, _D_reached_6771, _count_6794, _condition_6797, __G_L_6778_nonfill_6829, finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1), finch_size(_G_L_6778, 0), finch_size(_G_L_6778, 1), finch_size(__D_frontier_6770_prev_6804, 0), finch_size(__D_frontier_6770_prev_6804, 1), finch_size(_D_reached_6771, 0), finch_size(_D_reached_6771, 1))
                    _count_6794 = glam_release!(_count_6794, glam_args)
                    while _condition_6797[]
                        _condition_6797 = glam_release!(_condition_6797, glam_args)
                        _active_6805 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_6770_prev_6804, 0), finch_size(__D_frontier_6770_prev_6804, 1), ))
                        _active_result_6830 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_6770_prev_6804, 0), finch_size(__D_frontier_6770_prev_6804, 1), ))
                        __D_reached_6771_new_6827 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_6770_prev_6804, 0), finch_size(__D_frontier_6770_prev_6804, 1), ))
                        __D_reached_6771_merged_6828 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_6770_prev_6804, 0), finch_size(__D_frontier_6770_prev_6804, 1), ))
                        _count_6794 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_6797 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_6771, glam_args)
                        (__D_frontier_6770_prev_6804, __G_L_6778_nonfill_6829, _D_frontier_6770, _D_reached_6771, _G_H_6781, _G_L_6778, _bucket_6792, _condition_6797, _delta_6768, _hi_6796, _lo_6795, _start_6769, D, ) = kernel_418577365c5945b9b5343f1248230415(__D_frontier_6770_prev_6804, _D_frontier_6770, __G_L_6778_nonfill_6829, _G_L_6778, _D_reached_6771, _lo_6795, _hi_6796, D, _G_H_6781, _bucket_6792, _delta_6768, _start_6769, _active_6805, _active_result_6830, __D_reached_6771_new_6827, __D_reached_6771_merged_6828, _count_6794, _condition_6797, finch_size(__D_frontier_6770_prev_6804, 0), finch_size(__D_frontier_6770_prev_6804, 1), finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1), finch_size(__G_L_6778_nonfill_6829, 1), finch_size(_active_6805, 0), finch_size(_active_6805, 1), finch_size(_active_result_6830, 0), finch_size(_active_result_6830, 1), finch_size(__D_reached_6771_merged_6828, 0), finch_size(__D_reached_6771_merged_6828, 1))
                        __D_reached_6771_new_6827 = glam_release!(__D_reached_6771_new_6827, glam_args)
                        _active_6805 = glam_release!(_active_6805, glam_args)
                        _active_result_6830 = glam_release!(_active_result_6830, glam_args)
                        _count_6794 = glam_release!(_count_6794, glam_args)
                    end
                    _condition_6797 = glam_release!(_condition_6797, glam_args)
                    break
                end
                _condition_6797 = glam_release!(_condition_6797, glam_args)
                _D_frontier_6770 = glam_release!(_D_frontier_6770, glam_args)
                _D_frontier_6770 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_6771 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_6793 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_6798 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_6770_prev_6806, __D_reached_6771_last_6808, _G_H_6781, _G_L_6778, _bucket_6792, _condition_6798, _delta_6768, _start_6769, D, ) = kernel_12c1aaf8b38c47fea94c9b4724a3d282(D, _lo_6795, _hi_6796, _G_H_6781, _bucket_6792, _start_6769, _delta_6768, _G_L_6778, _D_frontier_6770, _D_reached_6771, _remaining_6793, _condition_6798, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_6781, 1), finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1), finch_size(_D_reached_6771, 0), finch_size(_D_reached_6771, 1))
                _hi_6796 = glam_release!(_hi_6796, glam_args)
                _lo_6795 = glam_release!(_lo_6795, glam_args)
                _remaining_6793 = glam_release!(_remaining_6793, glam_args)
                ___G_L_6778_T_6844_found_6861 = glam_has_transpose(_G_L_6778, (1, 0,))
                if ___G_L_6778_T_6844_found_6861[]
                    ___G_L_6778_T_6844_found_6861 = glam_release!(___G_L_6778_T_6844_found_6861, glam_args)
                    __G_L_6778_T_6844 = glam_transpose(_G_L_6778, (1, 0,))
                else
                    ___G_L_6778_T_6844_found_6861 = glam_release!(___G_L_6778_T_6844_found_6861, glam_args)
                    __G_L_6778_T_6844 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_6778, 1), finch_size(_G_L_6778, 0), ))
                    ___G_L_6778_T_6844_staged_7661 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_6778, 1), finch_size(_G_L_6778, 0), ))
                    (__D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_L_6778_T_6844, _G_H_6781, _G_L_6778, _bucket_6792, _condition_6798, _delta_6768, _start_6769, D, ) = kernel_54f19eef4cf74520b3966ed43e9ee5ea(_G_L_6778, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, _G_H_6781, _bucket_6792, _condition_6798, _delta_6768, _start_6769, D, __G_L_6778_T_6844, ___G_L_6778_T_6844_staged_7661, finch_size(_G_L_6778, 0), finch_size(_G_L_6778, 1), finch_size(___G_L_6778_T_6844_staged_7661, 0), finch_size(___G_L_6778_T_6844_staged_7661, 1))
                    ___G_L_6778_T_6844_staged_7661 = glam_release!(___G_L_6778_T_6844_staged_7661, glam_args)
                end
                __G_L_6778_stored_6847 = glam_dimension_size(_G_L_6778, 1)
                ___G_L_6778_T_6844_stored_6846 = glam_dimension_size(__G_L_6778_T_6844, 1)
                __G_H_6781_nonfill_6825 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_H_6781, 0), finch_size(_G_H_6781, 1), ))
                __G_L_6778_nonfill_6819 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_6778, 0), finch_size(_G_L_6778, 1), ))
                (___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_T_6844, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _G_H_6781, _G_L_6778, _bucket_6792, _condition_6798, _delta_6768, _start_6769, D, ) = kernel_7345bcb60cf745e79507b5e9a07337b6(_G_H_6781, _G_L_6778, ___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_L_6778_T_6844, __G_L_6778_stored_6847, _bucket_6792, _condition_6798, _delta_6768, _start_6769, D, __G_H_6781_nonfill_6825, __G_L_6778_nonfill_6819, finch_size(_G_H_6781, 0), finch_size(_G_H_6781, 1), finch_size(_G_L_6778, 0), finch_size(_G_L_6778, 1))
                while _condition_6798[]
                    _condition_6798 = glam_release!(_condition_6798, glam_args)
                    _lo_6795 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_6796 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_frontier_6770 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_6794 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_6797 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_T_6844, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _D_frontier_6770, _G_H_6781, _G_L_6778, _bucket_6792, _condition_6797, _delta_6768, _hi_6796, _lo_6795, _start_6769, D, ) = kernel_6b1e64820bc5491ba990dd8c0f2e58ca(_start_6769, _bucket_6792, _delta_6768, D, ___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_T_6844, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _G_H_6781, _G_L_6778, _lo_6795, _hi_6796, _D_frontier_6770, _count_6794, _condition_6797, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1))
                    _count_6794 = glam_release!(_count_6794, glam_args)
                    while _condition_6797[]
                        _condition_6797 = glam_release!(_condition_6797, glam_args)
                        __D_frontier_6770_prev_6804 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1), ))
                        (___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6804, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_T_6844, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _D_frontier_6770, _G_H_6781, _G_L_6778, _bucket_6792, _delta_6768, _hi_6796, _lo_6795, _start_6769, D, ) = kernel_ef7cadc9777a44b997a8dcc30faac7eb(_D_frontier_6770, ___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_T_6844, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _G_H_6781, _G_L_6778, _bucket_6792, _delta_6768, _hi_6796, _lo_6795, _start_6769, D, __D_frontier_6770_prev_6804, finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1))
                        __D_frontier_6770_stored_6845 = glam_dimension_size(_D_frontier_6770, 1)
                        _push_pull_cost_6848 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_6849 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_6850 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6804, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_T_6844, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _D_frontier_6770, _G_H_6781, _G_L_6778, _bucket_6792, _delta_6768, _hi_6796, _lo_6795, _push_pull_condition_6850, _start_6769, D, ) = kernel_171708c9dc9245c7b14fca709fd7b8ac(_D_frontier_6770, __G_L_6778_T_6844, __D_frontier_6770_stored_6845, ___G_L_6778_T_6844_stored_6846, _G_L_6778, __G_L_6778_stored_6847, __D_frontier_6770_prev_6804, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_nonfill_6819, _G_H_6781, _bucket_6792, _delta_6768, _hi_6796, _lo_6795, _start_6769, D, _push_pull_cost_6848, _push_pull_cost_6849, _push_pull_condition_6850)
                        __D_frontier_6770_stored_6845 = glam_release!(__D_frontier_6770_stored_6845, glam_args)
                        _push_pull_cost_6848 = glam_release!(_push_pull_cost_6848, glam_args)
                        _push_pull_cost_6849 = glam_release!(_push_pull_cost_6849, glam_args)
                        if _push_pull_condition_6850[]
                            _push_pull_condition_6850 = glam_release!(_push_pull_condition_6850, glam_args)
                            _D_reached_6771 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_6770, 0), finch_size(__G_L_6778_T_6844, 0), ))
                            _short_circuit_8014 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6804, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_T_6844, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _D_reached_6771, _G_H_6781, _G_L_6778, _bucket_6792, _delta_6768, _hi_6796, _lo_6795, _start_6769, D, ) = kernel_64b8344bba02428e81f536fb77682c33(_D_frontier_6770, __G_L_6778_T_6844, ___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6804, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _G_H_6781, _G_L_6778, _bucket_6792, _delta_6768, _hi_6796, _lo_6795, _start_6769, D, _D_reached_6771, _short_circuit_8014, finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1), finch_size(__G_L_6778_T_6844, 0))
                            _D_frontier_6770 = glam_release!(_D_frontier_6770, glam_args)
                            _short_circuit_8014 = glam_release!(_short_circuit_8014, glam_args)
                        else
                            _push_pull_condition_6850 = glam_release!(_push_pull_condition_6850, glam_args)
                            _D_reached_6771 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_6770, 0), finch_size(_G_L_6778, 1), ))
                            (___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6804, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_T_6844, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _D_reached_6771, _G_H_6781, _G_L_6778, _bucket_6792, _delta_6768, _hi_6796, _lo_6795, _start_6769, D, ) = kernel_20b8b39bdc314a0dba12dcc6c0f1709d(_D_frontier_6770, _G_L_6778, ___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6804, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_T_6844, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _G_H_6781, _bucket_6792, _delta_6768, _hi_6796, _lo_6795, _start_6769, D, _D_reached_6771, finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1), finch_size(_G_L_6778, 1))
                            _D_frontier_6770 = glam_release!(_D_frontier_6770, glam_args)
                        end
                        _D_frontier_6770 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_reached_6771, 0), finch_size(_D_reached_6771, 1), ))
                        _count_6794 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_6797 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6804, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_T_6844, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _D_frontier_6770, _D_reached_6771, _G_H_6781, _G_L_6778, _bucket_6792, _condition_6797, _delta_6768, _hi_6796, _lo_6795, _start_6769, D, ) = kernel_0dca26f7f04c470faaf430044339b1ef(_D_reached_6771, _lo_6795, _hi_6796, D, ___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6804, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_T_6844, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _G_H_6781, _G_L_6778, _bucket_6792, _delta_6768, _start_6769, _D_frontier_6770, _count_6794, _condition_6797, finch_size(_D_reached_6771, 0), finch_size(_D_reached_6771, 1), finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1))
                        _count_6794 = glam_release!(_count_6794, glam_args)
                        while _condition_6797[]
                            _condition_6797 = glam_release!(_condition_6797, glam_args)
                            _active_6805 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_6770_prev_6804, 0), finch_size(__D_frontier_6770_prev_6804, 1), ))
                            _active_result_6820 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_6770_prev_6804, 0), finch_size(__D_frontier_6770_prev_6804, 1), ))
                            __D_reached_6771_new_6817 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_6770_prev_6804, 0), finch_size(__D_frontier_6770_prev_6804, 1), ))
                            __D_reached_6771_merged_6818 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_6770_prev_6804, 0), finch_size(__D_frontier_6770_prev_6804, 1), ))
                            _count_6794 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            _condition_6797 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(_D_reached_6771, glam_args)
                            (___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6804, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_T_6844, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _D_frontier_6770, _D_reached_6771, _G_H_6781, _G_L_6778, _bucket_6792, _condition_6797, _delta_6768, _hi_6796, _lo_6795, _start_6769, D, ) = kernel_4f52092dab014768a03507d2137b4166(__D_frontier_6770_prev_6804, _D_frontier_6770, __G_L_6778_nonfill_6819, _G_L_6778, _D_reached_6771, _lo_6795, _hi_6796, D, ___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_T_6844, __G_L_6778_stored_6847, _G_H_6781, _bucket_6792, _delta_6768, _start_6769, _active_6805, _active_result_6820, __D_reached_6771_new_6817, __D_reached_6771_merged_6818, _count_6794, _condition_6797, finch_size(__D_frontier_6770_prev_6804, 0), finch_size(__D_frontier_6770_prev_6804, 1), finch_size(_D_frontier_6770, 0), finch_size(_D_frontier_6770, 1), finch_size(__G_L_6778_nonfill_6819, 1), finch_size(_active_6805, 0), finch_size(_active_6805, 1), finch_size(_active_result_6820, 0), finch_size(_active_result_6820, 1), finch_size(__D_reached_6771_merged_6818, 0), finch_size(__D_reached_6771_merged_6818, 1))
                            __D_reached_6771_new_6817 = glam_release!(__D_reached_6771_new_6817, glam_args)
                            _active_6805 = glam_release!(_active_6805, glam_args)
                            _active_result_6820 = glam_release!(_active_result_6820, glam_args)
                            _count_6794 = glam_release!(_count_6794, glam_args)
                        end
                        _condition_6797 = glam_release!(_condition_6797, glam_args)
                        break
                    end
                    _condition_6797 = glam_release!(_condition_6797, glam_args)
                    _D_frontier_6770 = glam_release!(_D_frontier_6770, glam_args)
                    _D_frontier_6770 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_6807 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_result_6826 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_reached_6771_new_6823 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_reached_6771_merged_6824 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _remaining_6793 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_6798 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(__D_reached_6771_last_6808, glam_args)
                    (___G_L_6778_T_6844_stored_6846, __D_frontier_6770_prev_6806, __D_reached_6771_last_6808, __G_H_6781_nonfill_6825, __G_L_6778_T_6844, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _G_H_6781, _G_L_6778, _bucket_6792, _condition_6798, _delta_6768, _start_6769, D, ) = kernel_6d61ab6f69a844b78537295599f4d47e(D, _lo_6795, _hi_6796, __D_frontier_6770_prev_6806, __G_H_6781_nonfill_6825, _G_H_6781, __D_reached_6771_last_6808, _bucket_6792, _start_6769, _delta_6768, ___G_L_6778_T_6844_stored_6846, __G_L_6778_T_6844, __G_L_6778_nonfill_6819, __G_L_6778_stored_6847, _G_L_6778, _D_frontier_6770, _active_6807, _active_result_6826, __D_reached_6771_new_6823, __D_reached_6771_merged_6824, _remaining_6793, _condition_6798, finch_size(D, 0), finch_size(D, 1), finch_size(__D_frontier_6770_prev_6806, 0), finch_size(__D_frontier_6770_prev_6806, 1), finch_size(__G_H_6781_nonfill_6825, 1), finch_size(_D_frontier_6770, 1), finch_size(_active_6807, 0), finch_size(_active_6807, 1), finch_size(_active_result_6826, 0), finch_size(_active_result_6826, 1), finch_size(__D_reached_6771_merged_6824, 0), finch_size(__D_reached_6771_merged_6824, 1))
                    __D_reached_6771_new_6823 = glam_release!(__D_reached_6771_new_6823, glam_args)
                    _D_frontier_6770 = glam_release!(_D_frontier_6770, glam_args)
                    _active_6807 = glam_release!(_active_6807, glam_args)
                    _active_result_6826 = glam_release!(_active_result_6826, glam_args)
                    _hi_6796 = glam_release!(_hi_6796, glam_args)
                    _lo_6795 = glam_release!(_lo_6795, glam_args)
                    _remaining_6793 = glam_release!(_remaining_6793, glam_args)
                end
                _condition_6798 = glam_release!(_condition_6798, glam_args)
                break
            end
            _condition_6798 = glam_release!(_condition_6798, glam_args)
            _G_H_6781 = glam_release!(_G_H_6781, glam_args)
            _G_L_6778 = glam_release!(_G_L_6778, glam_args)
            _bucket_6792 = glam_release!(_bucket_6792, glam_args)
            _delta_6768 = glam_release!(_delta_6768, glam_args)
            _start_6769 = glam_release!(_start_6769, glam_args)
        end
    else
        _condition_6801 = glam_release!(_condition_6801, glam_args)
        _changed_6880 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_6880, D, G, ) = kernel_054d2913c8384a9d9eeb653ba66afb5d(D, G, _changed_6880)
        while _changed_6880[]
            _changed_6880 = glam_release!(_changed_6880, glam_args)
            _D_prev_6809 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            (_D_prev_6809, D, D_new, G, ) = kernel_bc1d639623684b59b24e0e15b8bbd27b(D, G, _D_prev_6809, D_new, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            __G_T_6851_found_6864 = glam_has_transpose(G, (1, 0,))
            if __G_T_6851_found_6864[]
                __G_T_6851_found_6864 = glam_release!(__G_T_6851_found_6864, glam_args)
                _G_T_6851 = glam_transpose(G, (1, 0,))
            else
                __G_T_6851_found_6864 = glam_release!(__G_T_6851_found_6864, glam_args)
                _G_T_6851 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_6851_staged_8326 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 1), finch_size(G, 0), ))
                (_D_prev_6809, _G_T_6851, D, D_new, G, ) = kernel_c95e96a9b958496fada1e2725b9f0eef(G, _D_prev_6809, D, D_new, _G_T_6851, __G_T_6851_staged_8326, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_6851_staged_8326, 0), finch_size(__G_T_6851_staged_8326, 1))
                __G_T_6851_staged_8326 = glam_release!(__G_T_6851_staged_8326, glam_args)
            end
            _G_stored_6854 = glam_dimension_size(G, 1)
            __G_T_6851_stored_6853 = glam_dimension_size(_G_T_6851, 1)
            _changed_6867 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_6851_stored_6853, _D_prev_6809, _G_T_6851, _G_stored_6854, _changed_6867, D, D_new, G, ) = kernel_74344561e6334e7ca6d83e750654e4db(__G_T_6851_stored_6853, _D_prev_6809, _G_T_6851, _G_stored_6854, D, D_new, G, _changed_6867)
            while _changed_6867[]
                _changed_6867 = glam_release!(_changed_6867, glam_args)
                __D_prev_6809_prev_6868 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_6809, 0), finch_size(_D_prev_6809, 1), ))
                _D_new_prev_6876 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D_new, 0), finch_size(D_new, 1), ))
                _active_6810 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_prev_6809, 0), finch_size(_D_prev_6809, 1), ))
                (__D_prev_6809_prev_6868, __G_T_6851_stored_6853, _D_new_prev_6876, _D_prev_6809, _G_T_6851, _G_stored_6854, _active_6810, D, G, ) = kernel_f3263807765a4edd9bf3387df6892b7d(_D_prev_6809, D_new, D, __G_T_6851_stored_6853, _G_T_6851, _G_stored_6854, G, __D_prev_6809_prev_6868, _D_new_prev_6876, _active_6810, finch_size(_D_prev_6809, 0), finch_size(_D_prev_6809, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_active_6810, 0), finch_size(_active_6810, 1))
                D_new = glam_release!(D_new, glam_args)
                __active_6810_stored_6852 = glam_dimension_size(_active_6810, 1)
                _push_pull_cost_6855 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_6856 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_6857 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_prev_6809_prev_6868, __G_T_6851_stored_6853, _D_new_prev_6876, _D_prev_6809, _G_T_6851, _G_stored_6854, _active_6810, _push_pull_condition_6857, D, G, ) = kernel_d348e18c01514128bd9ec6351e54e4e8(_active_6810, _G_T_6851, __active_6810_stored_6852, __G_T_6851_stored_6853, G, _G_stored_6854, __D_prev_6809_prev_6868, _D_new_prev_6876, _D_prev_6809, D, _push_pull_cost_6855, _push_pull_cost_6856, _push_pull_condition_6857)
                __active_6810_stored_6852 = glam_release!(__active_6810_stored_6852, glam_args)
                _push_pull_cost_6855 = glam_release!(_push_pull_cost_6855, glam_args)
                _push_pull_cost_6856 = glam_release!(_push_pull_cost_6856, glam_args)
                if _push_pull_condition_6857[]
                    _push_pull_condition_6857 = glam_release!(_push_pull_condition_6857, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_6810, 0), finch_size(_G_T_6851, 0), ))
                    _short_circuit_8465 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_prev_6809_prev_6868, __G_T_6851_stored_6853, _D_new_prev_6876, _D_prev_6809, _G_T_6851, _G_stored_6854, D, D_new, G, ) = kernel_c2146a7371a4412491912056e1abf6d7(_active_6810, _G_T_6851, __D_prev_6809_prev_6868, __G_T_6851_stored_6853, _D_new_prev_6876, _D_prev_6809, _G_stored_6854, D, G, D_new, _short_circuit_8465, finch_size(_active_6810, 0), finch_size(_active_6810, 1), finch_size(_G_T_6851, 0))
                    _active_6810 = glam_release!(_active_6810, glam_args)
                    _short_circuit_8465 = glam_release!(_short_circuit_8465, glam_args)
                else
                    _push_pull_condition_6857 = glam_release!(_push_pull_condition_6857, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_6810, 0), finch_size(G, 1), ))
                    (__D_prev_6809_prev_6868, __G_T_6851_stored_6853, _D_new_prev_6876, _D_prev_6809, _G_T_6851, _G_stored_6854, D, D_new, G, ) = kernel_e8053e76a6d5416c90678d63bb69256c(_active_6810, G, __D_prev_6809_prev_6868, __G_T_6851_stored_6853, _D_new_prev_6876, _D_prev_6809, _G_T_6851, _G_stored_6854, D, D_new, finch_size(_active_6810, 0), finch_size(_active_6810, 1), finch_size(G, 1))
                    _active_6810 = glam_release!(_active_6810, glam_args)
                end
                __D_prev_6809_changed_6871 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_changed_6875 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_new_changed_6879 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_6867 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_6851_stored_6853, _D_prev_6809, _G_T_6851, _G_stored_6854, _changed_6867, D, D_new, G, ) = kernel_d266d698ad4f4f3ebaeea7cc2372a341(D, D_new, _D_prev_6809, __D_prev_6809_prev_6868, _D_new_prev_6876, __G_T_6851_stored_6853, _G_T_6851, _G_stored_6854, G, __D_prev_6809_changed_6871, _D_changed_6875, _D_new_changed_6879, _changed_6867, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_6809, 0), finch_size(_D_prev_6809, 1))
                __D_prev_6809_changed_6871 = glam_release!(__D_prev_6809_changed_6871, glam_args)
                __D_prev_6809_prev_6868 = glam_release!(__D_prev_6809_prev_6868, glam_args)
                _D_changed_6875 = glam_release!(_D_changed_6875, glam_args)
                _D_new_changed_6879 = glam_release!(_D_new_changed_6879, glam_args)
                _D_new_prev_6876 = glam_release!(_D_new_prev_6876, glam_args)
            end
            _changed_6867 = glam_release!(_changed_6867, glam_args)
            break
        end
        _changed_6880 = glam_release!(_changed_6880, glam_args)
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
