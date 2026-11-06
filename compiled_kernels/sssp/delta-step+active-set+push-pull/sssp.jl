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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16628 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#16628, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_117fd50f1597465fa13cff784eded2d4(v0,v1,v2)
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#16664 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16665 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#16665, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_240e2e50025a4b0a83bbc2d4594916e9(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#16634 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#16630, #init_arg#16634, #start#16631, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
    Finch.@finch_kernel function kernel_31f70b8b9ddf4d1d90f1268a34dc6243(v0,v1,v2,v3,v4,v5)
        v2[] <<Finch.initwrite(0.0)>>= 2.0
        v3 .= Inf
        for v8 = 1:v5
            v3[] <<min>>= v0[v8]
        end
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v4,v3,v0,v1
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#16642 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16663 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16632, #condition#16663, #delta#16630, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_700410dc65514374805f424258dcf9ad(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16644 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16651 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16672 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#16643, #condition#16651, #delta#16630, #init_arg#16672, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_59489a249a6548fd89a9ebc05b755b8e(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5[] <<Finch.initwrite(0)>>= 0
        v6[] <<Finch.initwrite(0)>>= 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v5,v7,v1,v8,v2,v3,v4
    end
end)

# block kernel 5
# arguments: #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16645 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16650 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, #D_bucket#16632, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #condition#16650, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_a725cf874a0e4e09bbf2dae0832b1b3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v23)
        v12[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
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
# arguments: #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#16720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#16721 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#16722 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, #D_bucket#16632, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #push_pull_condition#16722, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_4c47438bfaed44d0a05003528b22cdcf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= Inf
        for v27 = 1:v19
            v15[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        v16[] <<Finch.initwrite(0.0)>>= (max(finch_size(v1,0),1) * max(min(finch_size(v0,0),v2[]),1))
        v17[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v3,0)),1) * max(v4[],1))
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v2,v5,v6,v7,v0,v15,v1,v4,v8,v9,v10,v11,v12,v18,v13,v14,v3
    end
end)

# block kernel 7
# arguments: #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16648 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#17014 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, #D_bucket_prev#16633, #D_reached#16648, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_a5d4ab7341d543fc897b386815505b51(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16648 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, #D_bucket_prev#16633, #D_reached#16648, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_999b899a927e4c03b0c1d3523801de4f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16648 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16645 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16650 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16678 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, #D_bucket#16632, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #condition#16650, #delta#16630, #hi#16647, #init_arg#16678, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_0d25394354aa4a859c3536c670035e47(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v28)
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
        v19[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        return v6,v7,v8,v9,v16,v4,v10,v11,v5,v12,v18,v13,v3,v19,v2,v14,v0,v15
    end
end)

# block kernel 10
# arguments: ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16650 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, #D_bucket#16632, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #condition#16650, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_258adcb1c907405a9a676152db8de9cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 11
# arguments: #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#16726 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#16727 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#16728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #push_pull_condition#16728, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_a52212b6a43d42f3bdf3c81649925fbf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v29)
        v17 .= Inf
        for v30 = 1:v21
            v17[v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v30],v1[v30]),v1[v30],Inf)
        end
        for v31 = 1:v29
            if !isequal(v17[v31],Inf)
                v0[v31] := v1[v31]
            end
        end
        v18[] <<Finch.initwrite(0.0)>>= (max(finch_size(v2,0),1) * max(min(finch_size(v17,0),v3[]),1))
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v17,0),finch_size(v4,0)),1) * max(v5[],1))
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v3,v7,v8,v9,v10,v0,v2,v5,v17,v11,v12,v13,v14,v20,v15,v16,v4
    end
end)

# block kernel 12
# arguments: #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16648 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#17296 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, #D_bucket_prev#16633, #D_reached#16648, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_d8ce9b74617e4eb4aeaddad093752da7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16648 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, #D_bucket_prev#16633, #D_reached#16648, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_2f910cc59473479cb95c9e49ec3aadb5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16648 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16645 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16650 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, #D_bucket#16632, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #condition#16650, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_418a4a201337463b83d547e2bff87c43(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v30)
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
# arguments: #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16666_nnz#16682 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16666_use_dense#16680 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16666_to_sparse#16681 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_to_sparse#16681, ##active#16666_use_dense#16680, #D_bucket#16632, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_58de5a304029405f8a303c2cb65ad9f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v28)
        v16 .= Inf
        for v29 = 1:v20
            v16[v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v29],v1[v29]),v1[v29],Inf)
        end
        v17 .= 0
        for v30 = 1:v28
            v17[] += !isequal(v16[v30],Inf)
        end
        v18[] <<Finch.initwrite(false)>>= (v17[] > (0.1 * finch_size(v16,0)))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v19,v18,v1,v0,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 16
# arguments: #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_use_dense#16680 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_use_dense#16680, #D_bucket#16632, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_a7867bdcbfad45a79a81099dba8abf26(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, #D_bucket#16632, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_d8b1a82b4390411baf4b75f54a7e14ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: ##active#16666_stored#16683 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16666_use_dense#16680 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_use_dense#16680, #D_bucket#16632, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_3b80fb4b31f349dc92caa1748103de0e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v1,v18,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 19
# arguments: ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_use_dense#16680 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_use_dense#16680, #D_bucket#16632, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_b796cdd6dbe04a6b982ca541e4dd0ffb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= Inf
        for v27 = 1:v18
            v17[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        return v1,v2,v3,v4,v0,v5,v6,v7,v8,v9,v17,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 20
# arguments: ##active#16666_use_dense#16680 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, ##active#16666_use_dense#16680, #D_bucket#16632, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_7fc67411f3ee4814bc1e34d231611b4c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v18,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 21
# arguments: #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#16732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#16733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#16734 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #push_pull_condition#16734, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_58b4a5b70a1d446389a0e1bc7f828fa6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v30 = 1:v21
            if !isequal(v0[v30],Inf)
                v2[v30] := v1[v30]
            end
        end
        v18[] <<Finch.initwrite(0.0)>>= (max(finch_size(v3,0),1) * max(min(finch_size(v0,0),v4[]),1))
        v19[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v5,0)),1) * max(v6[],1))
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v7,v8,v4,v9,v10,v11,v2,v3,v6,v0,v12,v13,v14,v15,v20,v16,v17,v5
    end
end)

# block kernel 22
# arguments: #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16648 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#17882 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, #D_bucket_prev#16633, #D_reached#16648, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
# reuses kernel_d8ce9b74617e4eb4aeaddad093752da7

# block kernel 23
# arguments: #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16648 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, #D_bucket_prev#16633, #D_reached#16648, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
# reuses kernel_2f910cc59473479cb95c9e49ec3aadb5

# block kernel 24
# arguments: ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_f11cbc4af27e4939baf8feff8bfc0778(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v27 = 1:v18
            if !isequal(v0[v27],Inf)
                v2[v27] := v1[v27]
            end
        end
        return v3,v4,v5,v6,v0,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 25
# arguments: #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#16666_alt#16677_stored#16736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#16739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#16740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#16741 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #push_pull_condition#16741, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_039b2e5a080a4c3ab795815e0e75b100(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v19[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v5,v6,v7,v2,v8,v9,v10,v0,v4,v11,v12,v13,v14,v15,v20,v16,v17,v3
    end
end)

# block kernel 26
# arguments: ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16648 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#18029 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, #D_bucket_prev#16633, #D_reached#16648, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_dff8e62b21cc453e824eff749f7acb9c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16648 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, #D_bucket_prev#16633, #D_reached#16648, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_69acaa8c852c4310a1f3ae7ce8551be1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16648 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16645 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16650 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, #D_bucket#16632, #D_bucket_prev#16633, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #condition#16650, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
# reuses kernel_418a4a201337463b83d547e2bff87c43

# block kernel 29
# arguments: ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16666_in_alt#16684 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_alt#16684, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_25cc490bbb91435abe32e5645ac3a5e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 30
# arguments: ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_a55b08f1158d4fc1b657848f7472dd2a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v20 = 1:v13
            v12[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        return v1,v2,v3,v4,v5,v6,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 31
# arguments: #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#16644 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16651 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #condition#16651, #delta#16630, #start#16631, D, G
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
    Finch.@finch_kernel function kernel_7b3a592e760a49e69db6733581fc9552(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16653 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16662 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#16639, #G_L#16636, #bucket#16652, #condition#16662, #delta#16630, #start#16631, D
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
    Finch.@finch_kernel function kernel_0e8a3c99ab32444dbdd4f58faeb081c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
        v6[] <<Finch.initwrite(0)>>= 0
        v7[] <<Finch.initwrite(0)>>= 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v5,v4,v6,v8,v0,v2,v3
    end
end)

# block kernel 33
# arguments: #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16654 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16632, #G_H#16639, #G_L#16636, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_85988924f0be4c56a75dad44cfd2140f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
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
# arguments: #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16674 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #bucket#16652, #delta#16630, #hi#16656, #init_arg#16674, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_ed7b74cc1be64c27b3a176831fd6b127(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        for v18 = 1:v11
            v9[v18] <<Finch.initwrite(Inf)>>= v0[v18]
        end
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v0,v9,v1,v2,v3,v4,v5,v10,v6,v7,v8
    end
end)

# block kernel 35
# arguments: #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16654 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16686 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #init_arg#16686, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_15994d44de6b45368ce2b706e682b2ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v23)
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
        v14[] <<Finch.initwrite(0)>>= finch_size(v6,0)
        return v0,v5,v7,v1,v8,v13,v9,v4,v14,v3,v10,v2
    end
end)

# block kernel 36
# arguments: ##active#16667_alt#16685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16687 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16667_alt#16685, ##active#16667_in_dense#16687, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_399e4688f0854c38a466df090bc72800(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 37
# arguments: #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16667_alt#16685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16687 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16654 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16667_alt#16685, ##active#16667_in_dense#16687, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_c96eb776dd644238950805f6d9ee0e1b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v24,v25)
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
# arguments: #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_nnz#16690 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16667_use_dense#16688 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16667_to_sparse#16689 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16667_alt#16685, ##active#16667_to_sparse#16689, ##active#16667_use_dense#16688, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_d1043c2e33a54f9bb0fccb7e4c2e72cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
        v11 .= Inf
        for v24 = 1:v15
            v11[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24],v1[v24]),v1[v24],Inf)
        end
        v12 .= 0
        for v25 = 1:v23
            v12[] += !isequal(v11[v25],Inf)
        end
        v13[] <<Finch.initwrite(false)>>= (v12[] > (0.1 * finch_size(v11,0)))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v2,v14,v13,v1,v0,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 39
# arguments: #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_use_dense#16688 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16667_alt#16685, ##active#16667_use_dense#16688, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_7390989bfce7473f8a8f4f4ad872f93e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16667_alt#16685, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_20e108c30be149da8d82333937f81e1f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: ##active#16667_stored#16691 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16667_alt#16685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_use_dense#16688 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16667_alt#16685, ##active#16667_use_dense#16688, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_67a33e2569314c908afe1f87091400cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 42
# arguments: ##active#16667_alt#16685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16667_use_dense#16688 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16667_alt#16685, ##active#16667_use_dense#16688, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_9ef7d9d0f6054c04ab9c74be244f880f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v0,v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 43
# arguments: ##active#16667_use_dense#16688 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16667_alt#16685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16687 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16667_alt#16685, ##active#16667_in_dense#16687, ##active#16667_use_dense#16688, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_5a2e7c1d1e7449f890e7038b74336ccf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 44
# arguments: #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16667_alt#16685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16687 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16667_alt#16685, ##active#16667_in_dense#16687, #D_bucket_prev#16633, #D_reached#16657, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_a16ba2089f1e4259868b3c600c9be81d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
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
# arguments: ##active#16667_alt#16685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16667_in_dense#16687 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16667_alt#16685, ##active#16667_in_dense#16687, #D_bucket_prev#16633, #D_reached#16657, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_c1901bf93f824afa95edcb5ba02d5e53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16687 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16654 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16667_alt#16685, ##active#16667_in_dense#16687, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_a1862c8d0ad348e6ac65bd7101880025(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v25)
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
# arguments: ##active#16667_in_dense#16687 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_alt#16692 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16667_in_alt#16692, #G_H#16639, #G_L#16636, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_fa3cb71f13b443a88959adfba9e3d191(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 48
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16675 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16632_prev#16668, #D_bucket#16632, #G_H#16639, #G_L#16636, #bucket#16652, #delta#16630, #init_arg#16675, #start#16631, D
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
    Finch.@finch_kernel function kernel_f545ac8fde7b4167afa3e87c4301a28b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v8 .= Inf
        for v18 = 1:v11
            v8[v18] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v18] >= v1[]),(v0[v18] < v2[])),v0[v18],Inf)
        end
        v9 .= Inf
        for v19 = 1:v16
            v9[v19] <<Finch.initwrite(Inf)>>= v8[v19]
        end
        v10[] <<Finch.initwrite(0)>>= finch_size(v8,0)
        return v9,v8,v3,v4,v5,v6,v10,v7,v0
    end
end)

# block kernel 49
# arguments: #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16659 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#16653 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16662 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16673 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16632_prev#16668, #G_H#16639, #G_L#16636, #active#16669, #bucket#16652, #condition#16662, #delta#16630, #init_arg#16673, #start#16631, D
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
    Finch.@finch_kernel function kernel_5374206c432144b2a80ae227e3ff12b7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v21)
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
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v6,v1,v7,v8,v3,v11,v5,v12,v4,v2
    end
end)

# block kernel 50
# arguments: #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16662 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16702 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16632_prev#16668, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #condition#16662, #delta#16630, #init_arg#16702, #start#16631, D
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
    Finch.@finch_kernel function kernel_492d82c46c2f4c138b50ef3103862de9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 51
# arguments: ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16662 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #condition#16662, #delta#16630, #start#16631, D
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
    Finch.@finch_kernel function kernel_d9332c9974cd402497fa0f43d87ee890(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 52
# arguments: #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16654 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_9cbd9f3e82444341ab4dce7f15822ebc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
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
# arguments: #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16654 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16694 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #init_arg#16694, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_10a28f8bb540468abffbc45539550c33(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v21,v27,v28)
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
        v17[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        return v6,v7,v8,v0,v13,v9,v1,v5,v10,v16,v11,v4,v17,v3,v12,v2
    end
end)

# block kernel 54
# arguments: ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16695 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_in_dense#16695, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_fd4fc86550e44bd2a55313d5549ab4a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 55
# arguments: #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16695 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16654 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_in_dense#16695, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_819027a2fc4246ad983a419c1c41da53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v29,v30)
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
# arguments: #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_nnz#16698 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16667_use_dense#16696 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16667_to_sparse#16697 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_to_sparse#16697, ##active#16667_use_dense#16696, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_187373b582a24221889d31bfe816ecda(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v28)
        v14 .= Inf
        for v29 = 1:v18
            v14[v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v29],v1[v29]),v1[v29],Inf)
        end
        v15 .= 0
        for v30 = 1:v28
            v15[] += !isequal(v14[v30],Inf)
        end
        v16[] <<Finch.initwrite(false)>>= (v15[] > (0.1 * finch_size(v14,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v17,v16,v4,v5,v1,v0,v6,v7,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 57
# arguments: #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_use_dense#16696 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_use_dense#16696, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_1d754ea87d0642c89bbdc9a16c3ea4d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_707a453e10834defb2d19d0f928130bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: ##active#16667_stored#16699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_use_dense#16696 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_use_dense#16696, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_202ffeaaba3f48f7b992612eea9a311f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 60
# arguments: ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_use_dense#16696 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_use_dense#16696, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_769ac6112e124f59a3ac39e8a7b921c0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v27 = 1:v16
            v15[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 61
# arguments: ##active#16667_use_dense#16696 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16695 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_in_dense#16695, ##active#16667_use_dense#16696, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_c4729541a39c4ea78cc170fa9e5cb2cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 62
# arguments: #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16695 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_in_dense#16695, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket_prev#16633, #D_reached#16657, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_b516399a9f8049b0a052f732acbe7a63(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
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
# arguments: ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16695 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_in_dense#16695, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket_prev#16633, #D_reached#16657, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_20f098631bab419fb0695e3678e0d317(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16695 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16654 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_in_dense#16695, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_dfecf5924e6040c9879e4760a035e12e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v30)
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
# arguments: ##active#16667_in_dense#16695 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_alt#16700 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_in_alt#16700, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_623f2af1dc2c414eabe6532c68fba341(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 66
# arguments: ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #G_H#16639, #G_L#16636, #active#16667, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_534241c3228b42fc9df6a11730051e9c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 67
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16659 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#16653 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16662 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #condition#16662, #delta#16630, #start#16631, D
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
    Finch.@finch_kernel function kernel_7aa4e1beb0b3413eb00373918e75edc2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v26,v27)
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
# arguments: #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16654 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_8ae0865316fd4e3b97476a595ef8a43a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25)
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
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
# arguments: #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16654 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16694 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #init_arg#16694, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_a473d3d6046240ebb4cf661e783b5d91(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v22,v29,v30)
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
        v18[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        return v6,v7,v8,v0,v14,v9,v1,v5,v10,v11,v17,v12,v4,v18,v3,v13,v2
    end
end)

# block kernel 70
# arguments: ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16695 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_in_dense#16695, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_c2e71f9a9dec45b1b9b54348c371e665(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] <<Finch.initwrite(false)>>= true
        return v0,v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 71
# arguments: #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16695 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16654 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_in_dense#16695, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_f88f618883404a40b957fd76791ff613(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v24,v31,v32)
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
# arguments: #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_nnz#16698 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16667_use_dense#16696 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16667_to_sparse#16697 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_to_sparse#16697, ##active#16667_use_dense#16696, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_befd80d3efa4433ab17b0f5266a69d01(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30)
        v15 .= Inf
        for v31 = 1:v19
            v15[v31] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31],v1[v31]),v1[v31],Inf)
        end
        v16 .= 0
        for v32 = 1:v30
            v16[] += !isequal(v15[v32],Inf)
        end
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * finch_size(v15,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v18,v17,v4,v5,v1,v0,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 73
# arguments: #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_use_dense#16696 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_use_dense#16696, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_00d676371e084d35ada72ed0d5dd4e75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_4606b183d41d43e6829135c2e09ee29c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##active#16667_stored#16699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_use_dense#16696 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_use_dense#16696, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_3501c8ec36be484eb5aae5903a4b5dad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 76
# arguments: ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_use_dense#16696 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_use_dense#16696, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_cb7993efcab043ea92621b62912e3f37(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v29 = 1:v17
            v16[v29] <<Finch.initwrite(Inf)>>= v0[v29]
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 77
# arguments: ##active#16667_use_dense#16696 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16695 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_in_dense#16695, ##active#16667_use_dense#16696, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_4481d1fca3cf49a784dd0e37c3975264(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 78
# arguments: #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16695 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_in_dense#16695, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket_prev#16633, #D_reached#16657, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_039821cbfbb14381af53afa7ea72aa54(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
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
# arguments: ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16695 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_in_dense#16695, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket_prev#16633, #D_reached#16657, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_c2bb057421e94ce195fb84352c71592a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16657 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_dense#16695 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16654 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_in_dense#16695, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #D_bucket_prev#16633, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #condition#16661, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_c6f6726a34a9415ba94f134ddff8bfdf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v32)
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
# arguments: ##active#16667_in_dense#16695 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16667_in_alt#16700 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16667_alt#16693, ##active#16667_in_alt#16700, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_472b9663944849ae8c8d950d23b58d03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 82
# arguments: ##active#16667_alt#16693 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #hi#16656, #lo#16655, #start#16631, D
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
    Finch.@finch_kernel function kernel_82135a5ad1c64ac28c3bf45cfc6bf34a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(Inf)>>= v0[v24]
        end
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 83
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_bucket#16632, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #start#16631, D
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
    Finch.@finch_kernel function kernel_00b4983b86f94ebc98a2be5479f6d98e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v24] >= v1[]),(v0[v24] < v2[])),v0[v24],Inf)
        end
        return v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v0
    end
end)

# block kernel 84
# arguments: ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_nnz#16706 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16669_use_dense#16704 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16669_to_sparse#16705 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_to_sparse#16705, ##active#16669_use_dense#16704, #D_bucket#16632, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #start#16631, D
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
    Finch.@finch_kernel function kernel_6b455b1d2f564c73bf7637ae500e383d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v23)
        v10 .= Inf
        for v24 = 1:v14
            v10[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24],v1[v24]),v1[v24],Inf)
        end
        v11 .= 0
        for v25 = 1:v23
            v11[] += !isequal(v10[v25],Inf)
        end
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v2,v13,v12,v1,v3,v4,v5,v10,v6,v7,v8,v9
    end
end)

# block kernel 85
# arguments: #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_use_dense#16704 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_use_dense#16704, #D_bucket#16632, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #start#16631, D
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
    Finch.@finch_kernel function kernel_5fab9b8dbe404f8e830e608b7c079eab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, #D_bucket#16632, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #start#16631, D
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
    Finch.@finch_kernel function kernel_fb765d1efcdb4be48810c13cdfc3d307(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: ##active#16669_stored#16707 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_use_dense#16704 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_use_dense#16704, #D_bucket#16632, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #start#16631, D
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
    Finch.@finch_kernel function kernel_dffb110428ca45f99802a2c3e6487db2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 88
# arguments: ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_use_dense#16704 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_use_dense#16704, #D_bucket#16632, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #start#16631, D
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
    Finch.@finch_kernel function kernel_47f04ff9d56a4156a230a64293bd94a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v22 = 1:v12
            v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v0,v2,v3,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 89
# arguments: ##active#16669_use_dense#16704 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_in_dense#16703, ##active#16669_use_dense#16704, #D_bucket#16632, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #start#16631, D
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
    Finch.@finch_kernel function kernel_68a68f3802a446cfba95db4b6ff4c1fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 90
# arguments: #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16659 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_reached_heavy#16659, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #start#16631, D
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
    Finch.@finch_kernel function kernel_cfabe095953842f2bd50d08064182f8a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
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
# arguments: ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16632 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16659 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #D_reached_heavy#16659, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #delta#16630, #start#16631, D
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
    Finch.@finch_kernel function kernel_9b7ea094d6ae42bcb7fc6b0ab963dd5b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16659 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#16652 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16632_prev#16668 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_alt#16701 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16639 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16636 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16667 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16669 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#16653 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16662 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16632_prev#16668, ##active#16669_alt#16701, ##active#16669_in_dense#16703, #G_H#16639, #G_L#16636, #active#16667, #active#16669, #bucket#16652, #condition#16662, #delta#16630, #start#16631, D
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
    Finch.@finch_kernel function kernel_012da0d9348b483aa563a0d24be641b7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: ##active#16669_in_dense#16703 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16669_in_alt#16708 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16669_in_alt#16708, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_32ff7f2744dc4b13a9cd98f6f7636c60(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 94
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16769 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#16769, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e732b7fbec5a493698b10999425f1302(v0,v1,v2)
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 95
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16676 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#16670, #init_arg#16676, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = 1
    Finch.@finch_kernel function kernel_d226d9c562444d9fb4de34b689440b42(v0,v1,v2,v3,v4)
        v2 .= Inf
        for v8 = 1:v4
            v2[v8] <<Finch.initwrite(Inf)>>= v0[v8]
        end
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v3,v0,v1
    end
end)

# block kernel 96
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16710 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#16670, #init_arg#16710, D, G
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
    Finch.@finch_kernel function kernel_32a8d4cd3944483b8b20c4370608fcbb(v0,v1,v2,v3,v4,v5,v6,v8,v11)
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
        v5[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v3,v5,v0,v1
    end
end)

# block kernel 97
# arguments: ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16671_in_dense#16711 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#16762 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16671_alt#16709, ##active#16671_in_dense#16711, #D_prev#16670, #changed#16762, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8054d2d704d74ce1a830d94303d33611(v0,v1,v2,v3,v4,v5)
        v4[] <<Finch.initwrite(false)>>= true
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 98
# arguments: #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16671_in_dense#16711 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16671_alt#16709, ##active#16671_in_dense#16711, #D_prev#16670, #active#16671, D, G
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
    Finch.@finch_kernel function kernel_f3f4b16c9e774b67bb000ac0be56a1f4(v0,v1,v2,v3,v4,v5,v6,v7,v10,v12,v13)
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
# arguments: ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16671_in_dense#16711 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16755 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_in_dense#16711, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, #changed#16755, D, G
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
    Finch.@finch_kernel function kernel_eb34b70b0ac44c508c5b4cd1de87ae0e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 100
# arguments: #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16671_in_dense#16711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#16670_prev#16756, ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_in_dense#16711, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, D, G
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
    Finch.@finch_kernel function kernel_5f6630dee7234156abcdaf9edfeceb27(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v20 = 1:v11
            v10[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        return v10,v1,v2,v3,v4,v0,v5,v6,v7,v8,v9
    end
end)

# block kernel 101
# arguments: #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16671_nnz#16714 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16671_use_dense#16712 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16671_to_sparse#16713 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16670_prev#16756, ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_to_sparse#16713, ##active#16671_use_dense#16712, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, D, G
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
    Finch.@finch_kernel function kernel_80e64724868140be9e47e16477d06a77(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v21)
        v9 .= Inf
        for v22 = 1:v13
            v9[v22] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v22],v1[v22]),v1[v22],Inf)
        end
        v10 .= 0
        for v23 = 1:v21
            v10[] += !isequal(v9[v23],Inf)
        end
        v11[] <<Finch.initwrite(false)>>= (v10[] > (0.1 * finch_size(v9,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v3,v4,v5,v12,v11,v0,v6,v7,v9,v1,v8
    end
end)

# block kernel 102
# arguments: #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_use_dense#16712 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#16670_prev#16756, ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_use_dense#16712, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, D, G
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
    Finch.@finch_kernel function kernel_7bb2fde48dd44668b8f9440aa330f35b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#16670_prev#16756, ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, D, G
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
    Finch.@finch_kernel function kernel_7426ae41b51347f2b69ce416e31764e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: ##active#16671_stored#16715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16671_use_dense#16712 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16670_prev#16756, ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_use_dense#16712, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, D, G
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
    Finch.@finch_kernel function kernel_fab3e68b747e4961b3f65da695eac411(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v1,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 105
# arguments: ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_use_dense#16712 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#16670_prev#16756, ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_use_dense#16712, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, D, G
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
    Finch.@finch_kernel function kernel_bb1f96b826274e72a5170d1f44dca3be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v20 = 1:v11
            v10[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 106
# arguments: ##active#16671_use_dense#16712 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16671_in_dense#16711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16670_prev#16756, ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_in_dense#16711, ##active#16671_use_dense#16712, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, D, G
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
    Finch.@finch_kernel function kernel_fe4b1ab78f384193ac411d392ef80756(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v11,v0,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 107
# arguments: #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16671_in_dense#16711 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#16745 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#16746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#16747 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16670_prev#16756, ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_in_dense#16711, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, #push_pull_condition#16747, D, G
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
    Finch.@finch_kernel function kernel_2b565968ad124f588e21d8c16a73a407(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v23 = 1:v14
            if !isequal(v0[v23],Inf)
                v2[v23] := v1[v23]
            end
        end
        v11[] <<Finch.initwrite(0.0)>>= (max(finch_size(v3,0),1) * max(min(finch_size(v0,0),v4[]),1))
        v12[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v5,0)),1) * max(v6[],1))
        v13[] <<Finch.initwrite(false)>>= (v11[] <= v12[])
        return v7,v4,v8,v9,v10,v2,v3,v6,v0,v13,v1,v5
    end
end)

# block kernel 108
# arguments: #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16671_in_dense#16711 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#21164 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#16670_prev#16756, ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_in_dense#16711, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, D, D_new, G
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
    Finch.@finch_kernel function kernel_dfb688245df64ac2a9f4e1f9fe90c453(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16671_in_dense#16711 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#16670_prev#16756, ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_in_dense#16711, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, D, D_new, G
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
    Finch.@finch_kernel function kernel_88a3275643774ca1a415d291acb7b452(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# arguments: ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_in_dense#16711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#16670_prev#16756, ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_in_dense#16711, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, D, G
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
    Finch.@finch_kernel function kernel_8321990721564337b53f7af3b863d8ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v20 = 1:v11
            if !isequal(v0[v20],Inf)
                v2[v20] := v1[v20]
            end
        end
        return v3,v4,v5,v0,v6,v2,v7,v8,v9,v1,v10
    end
end)

# block kernel 111
# arguments: #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#16671_alt#16709_stored#16749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16671_in_dense#16711 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#16752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#16753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#16754 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16670_prev#16756, ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_in_dense#16711, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, #push_pull_condition#16754, D, G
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
    Finch.@finch_kernel function kernel_dc6621b9712645a491fefc4acdc8cc63(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v13[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v5,v6,v2,v7,v8,v9,v0,v4,v10,v14,v11,v3
    end
end)

# block kernel 112
# arguments: ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_in_dense#16711 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#21278 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#16670_prev#16756, ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_in_dense#16711, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, D, D_new, G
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
    Finch.@finch_kernel function kernel_53b79eee0d0f450ca267024669dc58f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_in_dense#16711 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#16670_prev#16756, ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_in_dense#16711, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, D, D_new, G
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
    Finch.@finch_kernel function kernel_d51039bf050243e2b0f44d6f6f467eb7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16670 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16670_prev#16756 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16742_stored#16743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16748_stored#16750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16671_alt#16709 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16671_in_dense#16711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#16742 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16671 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16670_changed#16758 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#16761 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#16755 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16742_stored#16743, ##G_T#16748_stored#16750, ##active#16671_alt#16709, ##active#16671_in_dense#16711, #D_prev#16670, #G_T#16742, #G_stored#16744, #active#16671, #changed#16755, D, G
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
    Finch.@finch_kernel function kernel_4aa10fd7111143ff9a0afc3b54c29f07(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
        v14[] <<Finch.initwrite(false)>>= Finch.or(v12[],v13[])
        return v4,v5,v6,v7,v2,v8,v9,v10,v14,v0,v11
    end
end)

# block kernel 115
# arguments: ##active#16671_in_dense#16711 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16671_in_alt#16716 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16671_in_alt#16716, D
# reuses kernel_32ff7f2744dc4b13a9cd98f6f7636c60

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function sssp(G, source)
    local _init_arg_16628, D, _ok_16664, _condition_16665, _delta_16630, _start_16631, _init_arg_16634, _D_bucket_16632, _ok_16642, _condition_16663, _bucket_16643, _remaining_16644, _condition_16651, _init_arg_16672, _active_16666, _G_T_16717, _G_stored_16719, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _lo_16646, _hi_16647, _count_16645, _condition_16650, _D_bucket_prev_16633, _push_pull_cost_16720, _push_pull_cost_16721, _push_pull_condition_16722, _D_reached_16648, _short_circuit_17014, _init_arg_16678, __active_16666_alt_16677, __active_16666_in_dense_16679, _push_pull_cost_16726, _push_pull_cost_16727, _push_pull_condition_16728, _short_circuit_17296, __active_16666_nnz_16682, __active_16666_use_dense_16680, __active_16666_to_sparse_16681, __active_16666_stored_16683, _push_pull_cost_16732, _push_pull_cost_16733, _push_pull_condition_16734, _short_circuit_17882, ___active_16666_alt_16677_stored_16736, _push_pull_cost_16739, _push_pull_cost_16740, _push_pull_condition_16741, _short_circuit_18029, __active_16666_in_alt_16684, _G_L_16636, _G_H_16639, _bucket_16652, _remaining_16653, _condition_16662, _lo_16655, _hi_16656, _count_16654, _condition_16661, _init_arg_16674, _active_16667, _D_reached_16657, _init_arg_16686, __active_16667_alt_16685, __active_16667_in_dense_16687, __active_16667_nnz_16690, __active_16667_use_dense_16688, __active_16667_to_sparse_16689, __active_16667_stored_16691, __active_16667_in_alt_16692, __D_bucket_16632_prev_16668, _init_arg_16675, _active_16669, _D_reached_heavy_16659, _init_arg_16673, _init_arg_16702, __active_16669_alt_16701, __active_16669_in_dense_16703, _init_arg_16694, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16667_nnz_16698, __active_16667_use_dense_16696, __active_16667_to_sparse_16697, __active_16667_stored_16699, __active_16667_in_alt_16700, __active_16669_nnz_16706, __active_16669_use_dense_16704, __active_16669_to_sparse_16705, __active_16669_stored_16707, __active_16669_in_alt_16708, _changed_16769, _D_prev_16670, _init_arg_16676, _active_16671, D_new, _init_arg_16710, __active_16671_alt_16709, __active_16671_in_dense_16711, _changed_16762, _G_T_16742, _G_stored_16744, __G_T_16742_stored_16743, __G_T_16748_stored_16750, _changed_16755, __D_prev_16670_prev_16756, __active_16671_nnz_16714, __active_16671_use_dense_16712, __active_16671_to_sparse_16713, __active_16671_stored_16715, _push_pull_cost_16745, _push_pull_cost_16746, _push_pull_condition_16747, _short_circuit_21164, ___active_16671_alt_16709_stored_16749, _push_pull_cost_16752, _push_pull_cost_16753, _push_pull_condition_16754, _short_circuit_21278, __D_prev_16670_changed_16758, _D_changed_16761, __active_16671_in_alt_16716
    glam_args = (G, source, )
    _init_arg_16628 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_16628, G, source, ) = kernel_117fd50f1597465fa13cff784eded2d4(G, source, _init_arg_16628)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16628[]))), Int(_init_arg_16628[])))
    _init_arg_16628 = glam_release!(_init_arg_16628, glam_args)
    _ok_16664 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_16665 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_16665, D, G, ) = kernel_240e2e50025a4b0a83bbc2d4594916e9(D, source, G, _ok_16664, _condition_16665, finch_size(G, 0), finch_size(G, 1))
    _ok_16664 = glam_release!(_ok_16664, glam_args)
    if _condition_16665[]
        _condition_16665 = glam_release!(_condition_16665, glam_args)
        _delta_16630 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_16631 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_16634 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_16630, _init_arg_16634, _start_16631, D, G, ) = kernel_31f70b8b9ddf4d1d90f1268a34dc6243(D, G, _delta_16630, _start_16631, _init_arg_16634, finch_size(D, 0))
        _D_bucket_16632 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16634[]))), Int(_init_arg_16634[])))
        _init_arg_16634 = glam_release!(_init_arg_16634, glam_args)
        _ok_16642 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_16663 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_16632, _condition_16663, _delta_16630, _start_16631, D, G, ) = kernel_700410dc65514374805f424258dcf9ad(G, _delta_16630, _D_bucket_16632, _start_16631, D, _ok_16642, _condition_16663, finch_size(G, 0), finch_size(G, 1))
        _ok_16642 = glam_release!(_ok_16642, glam_args)
        if _condition_16663[]
            _condition_16663 = glam_release!(_condition_16663, glam_args)
            _bucket_16643 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_16644 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_16651 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_16672 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_bucket_16643, _condition_16651, _delta_16630, _init_arg_16672, _start_16631, D, G, ) = kernel_59489a249a6548fd89a9ebc05b755b8e(_D_bucket_16632, _delta_16630, _start_16631, D, G, _bucket_16643, _remaining_16644, _condition_16651, _init_arg_16672)
            _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
            _remaining_16644 = glam_release!(_remaining_16644, glam_args)
            _active_16666 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16672[]))), Int(_init_arg_16672[])))
            _init_arg_16672 = glam_release!(_init_arg_16672, glam_args)
            _G_T_16717 = glam_transpose(G, (1, 0,))
            _G_stored_16719 = glam_dimension_size(G, 1)
            __G_T_16717_stored_16718 = glam_dimension_size(_G_T_16717, 1)
            __G_T_16723_stored_16724 = glam_dimension_size(_G_T_16717, 1)
            __G_T_16729_stored_16730 = glam_dimension_size(_G_T_16717, 1)
            __G_T_16735_stored_16737 = glam_dimension_size(_G_T_16717, 1)
            while _condition_16651[]
                _condition_16651 = glam_release!(_condition_16651, glam_args)
                _lo_16646 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16647 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_16645 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16650 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_16632, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _condition_16650, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_a725cf874a0e4e09bbf2dae0832b1b3f(_start_16631, _bucket_16643, _delta_16630, D, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _G_T_16717, _G_stored_16719, _active_16666, G, _lo_16646, _hi_16647, _D_bucket_16632, _count_16645, _condition_16650, finch_size(D, 0), finch_size(_D_bucket_16632, 0))
                _count_16645 = glam_release!(_count_16645, glam_args)
                while _condition_16650[]
                    _condition_16650 = glam_release!(_condition_16650, glam_args)
                    _D_bucket_prev_16633 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16632, 0), ))
                    _push_pull_cost_16720 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_16721 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_16722 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _push_pull_condition_16722, _start_16631, D, G, ) = kernel_4c47438bfaed44d0a05003528b22cdcf(_D_bucket_16632, _G_T_16717, __G_T_16717_stored_16718, G, _G_stored_16719, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _D_bucket_prev_16633, _push_pull_cost_16720, _push_pull_cost_16721, _push_pull_condition_16722, finch_size(_D_bucket_16632, 0))
                    _push_pull_cost_16720 = glam_release!(_push_pull_cost_16720, glam_args)
                    _push_pull_cost_16721 = glam_release!(_push_pull_cost_16721, glam_args)
                    if _push_pull_condition_16722[]
                        _push_pull_condition_16722 = glam_release!(_push_pull_condition_16722, glam_args)
                        _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_16717, 0), ))
                        _short_circuit_17014 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_a5d4ab7341d543fc897b386815505b51(_D_bucket_16632, _G_T_16717, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_prev_16633, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, _D_reached_16648, _short_circuit_17014, finch_size(_D_bucket_16632, 0), finch_size(_G_T_16717, 0))
                        _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                        _short_circuit_17014 = glam_release!(_short_circuit_17014, glam_args)
                    else
                        _push_pull_condition_16722 = glam_release!(_push_pull_condition_16722, glam_args)
                        _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                        (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_999b899a927e4c03b0c1d3523801de4f(_D_bucket_16632, G, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _D_reached_16648, finch_size(_D_bucket_16632, 0), finch_size(G, 1))
                        _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                    end
                    _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_16645 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16650 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_16678 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _condition_16650, _delta_16630, _hi_16647, _init_arg_16678, _lo_16646, _start_16631, D, G, ) = kernel_0d25394354aa4a859c3536c670035e47(D, _D_reached_16648, _lo_16646, _hi_16647, _D_bucket_prev_16633, _active_16666, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _G_T_16717, _G_stored_16719, _bucket_16643, _delta_16630, _start_16631, G, _D_bucket_16632, _count_16645, _condition_16650, _init_arg_16678, finch_size(D, 0), finch_size(_D_reached_16648, 0), finch_size(_D_bucket_16632, 0))
                    _D_reached_16648 = glam_release!(_D_reached_16648, glam_args)
                    _count_16645 = glam_release!(_count_16645, glam_args)
                    __active_16666_alt_16677 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16678[]))), Int(_init_arg_16678[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16678[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_16678 = glam_release!(_init_arg_16678, glam_args)
                    __active_16666_in_dense_16679 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _condition_16650, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_258adcb1c907405a9a676152db8de9cc(__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _condition_16650, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, __active_16666_in_dense_16679)
                    while _condition_16650[]
                        _condition_16650 = glam_release!(_condition_16650, glam_args)
                        _active_16666 = glam_release!(_active_16666, glam_args)
                        _active_16666 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16633, 0), ))
                        _push_pull_cost_16726 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_16727 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_16728 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _push_pull_condition_16728, _start_16631, D, G, ) = kernel_a52212b6a43d42f3bdf3c81649925fbf(_D_bucket_prev_16633, _D_bucket_16632, _G_T_16717, __G_T_16723_stored_16724, G, _G_stored_16719, __G_T_16717_stored_16718, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _active_16666, _push_pull_cost_16726, _push_pull_cost_16727, _push_pull_condition_16728, finch_size(_D_bucket_prev_16633, 0), finch_size(_active_16666, 0))
                        _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                        _push_pull_cost_16726 = glam_release!(_push_pull_cost_16726, glam_args)
                        _push_pull_cost_16727 = glam_release!(_push_pull_cost_16727, glam_args)
                        if _push_pull_condition_16728[]
                            _push_pull_condition_16728 = glam_release!(_push_pull_condition_16728, glam_args)
                            _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_16717, 0), ))
                            _short_circuit_17296 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_d8ce9b74617e4eb4aeaddad093752da7(_active_16666, _G_T_16717, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_stored_16719, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, _D_reached_16648, _short_circuit_17296, finch_size(_active_16666, 0), finch_size(_G_T_16717, 0))
                            _short_circuit_17296 = glam_release!(_short_circuit_17296, glam_args)
                        else
                            _push_pull_condition_16728 = glam_release!(_push_pull_condition_16728, glam_args)
                            _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_2f910cc59473479cb95c9e49ec3aadb5(_active_16666, G, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _D_reached_16648, finch_size(_active_16666, 0), finch_size(G, 1))
                        end
                        _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _count_16645 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16650 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _condition_16650, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_418a4a201337463b83d547e2bff87c43(D, _D_reached_16648, _lo_16646, _hi_16647, _D_bucket_prev_16633, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _start_16631, G, _D_bucket_16632, _count_16645, _condition_16650, finch_size(D, 0), finch_size(_D_reached_16648, 0), finch_size(_D_bucket_16632, 0))
                        _D_reached_16648 = glam_release!(_D_reached_16648, glam_args)
                        _count_16645 = glam_release!(_count_16645, glam_args)
                        while _condition_16650[]
                            _condition_16650 = glam_release!(_condition_16650, glam_args)
                            if __active_16666_in_dense_16679[]
                                __active_16666_in_dense_16679 = glam_release!(__active_16666_in_dense_16679, glam_args)
                                _active_16666 = glam_release!(_active_16666, glam_args)
                                _active_16666 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16633, 0), ))
                                __active_16666_nnz_16682 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                __active_16666_use_dense_16680 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_16666_to_sparse_16681 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_to_sparse_16681, __active_16666_use_dense_16680, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_58de5a304029405f8a303c2cb65ad9f3(_D_bucket_prev_16633, _D_bucket_16632, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, _G_T_16717, _G_stored_16719, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, _active_16666, __active_16666_nnz_16682, __active_16666_use_dense_16680, __active_16666_to_sparse_16681, finch_size(_D_bucket_prev_16633, 0), finch_size(_active_16666, 0))
                                __active_16666_nnz_16682 = glam_release!(__active_16666_nnz_16682, glam_args)
                                if __active_16666_to_sparse_16681[]
                                    __active_16666_to_sparse_16681 = glam_release!(__active_16666_to_sparse_16681, glam_args)
                                    __active_16666_alt_16677 = glam_release!(__active_16666_alt_16677, glam_args)
                                    __active_16666_alt_16677 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16666, 0), ))
                                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_use_dense_16680, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_a7867bdcbfad45a79a81099dba8abf26(_active_16666, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_use_dense_16680, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, __active_16666_alt_16677, finch_size(_active_16666, 0))
                                else
                                    __active_16666_to_sparse_16681 = glam_release!(__active_16666_to_sparse_16681, glam_args)
                                end
                            else
                                __active_16666_in_dense_16679 = glam_release!(__active_16666_in_dense_16679, glam_args)
                                __active_16666_alt_16677 = glam_release!(__active_16666_alt_16677, glam_args)
                                __active_16666_alt_16677 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16633, 0), ))
                                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_d8b1a82b4390411baf4b75f54a7e14ad(_D_bucket_prev_16633, _D_bucket_16632, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, __active_16666_alt_16677, finch_size(_D_bucket_prev_16633, 0))
                                __active_16666_stored_16683 = glam_dimension_size(__active_16666_alt_16677, 0)
                                __active_16666_use_dense_16680 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_use_dense_16680, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_3b80fb4b31f349dc92caa1748103de0e(__active_16666_stored_16683, __active_16666_alt_16677, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, __active_16666_use_dense_16680)
                                __active_16666_stored_16683 = glam_release!(__active_16666_stored_16683, glam_args)
                                if __active_16666_use_dense_16680[]
                                    _active_16666 = glam_release!(_active_16666, glam_args)
                                    _active_16666 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16666_alt_16677, 0), ))
                                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_use_dense_16680, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_b796cdd6dbe04a6b982ca541e4dd0ffb(__active_16666_alt_16677, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_use_dense_16680, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, _active_16666, finch_size(__active_16666_alt_16677, 0))
                                end
                            end
                            __active_16666_in_dense_16679 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, __active_16666_use_dense_16680, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_7fc67411f3ee4814bc1e34d231611b4c(__active_16666_use_dense_16680, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, __active_16666_in_dense_16679)
                            if __active_16666_use_dense_16680[]
                                __active_16666_use_dense_16680 = glam_release!(__active_16666_use_dense_16680, glam_args)
                                _push_pull_cost_16732 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_cost_16733 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_condition_16734 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _push_pull_condition_16734, _start_16631, D, G, ) = kernel_58b4a5b70a1d446389a0e1bc7f828fa6(_active_16666, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, __G_T_16729_stored_16730, G, _G_stored_16719, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _push_pull_cost_16732, _push_pull_cost_16733, _push_pull_condition_16734, finch_size(_active_16666, 0))
                                _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                                _push_pull_cost_16732 = glam_release!(_push_pull_cost_16732, glam_args)
                                _push_pull_cost_16733 = glam_release!(_push_pull_cost_16733, glam_args)
                                if _push_pull_condition_16734[]
                                    _push_pull_condition_16734 = glam_release!(_push_pull_condition_16734, glam_args)
                                    _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_16717, 0), ))
                                    _short_circuit_17882 = Finch.ShortCircuitScalar{Inf, Float64}()
                                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_d8ce9b74617e4eb4aeaddad093752da7(_active_16666, _G_T_16717, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_stored_16719, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, _D_reached_16648, _short_circuit_17882, finch_size(_active_16666, 0), finch_size(_G_T_16717, 0))
                                    _short_circuit_17882 = glam_release!(_short_circuit_17882, glam_args)
                                else
                                    _push_pull_condition_16734 = glam_release!(_push_pull_condition_16734, glam_args)
                                    _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_2f910cc59473479cb95c9e49ec3aadb5(_active_16666, G, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _D_reached_16648, finch_size(_active_16666, 0), finch_size(G, 1))
                                end
                            else
                                __active_16666_use_dense_16680 = glam_release!(__active_16666_use_dense_16680, glam_args)
                                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_f11cbc4af27e4939baf8feff8bfc0778(__active_16666_alt_16677, _D_bucket_16632, _D_bucket_prev_16633, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_in_dense_16679, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, finch_size(__active_16666_alt_16677, 0))
                                _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                                ___active_16666_alt_16677_stored_16736 = glam_dimension_size(__active_16666_alt_16677, 0)
                                _push_pull_cost_16739 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_cost_16740 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_condition_16741 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _push_pull_condition_16741, _start_16631, D, G, ) = kernel_039b2e5a080a4c3ab795815e0e75b100(_G_T_16717, ___active_16666_alt_16677_stored_16736, __G_T_16735_stored_16737, G, _G_stored_16719, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _push_pull_cost_16739, _push_pull_cost_16740, _push_pull_condition_16741)
                                ___active_16666_alt_16677_stored_16736 = glam_release!(___active_16666_alt_16677_stored_16736, glam_args)
                                _push_pull_cost_16739 = glam_release!(_push_pull_cost_16739, glam_args)
                                _push_pull_cost_16740 = glam_release!(_push_pull_cost_16740, glam_args)
                                if _push_pull_condition_16741[]
                                    _push_pull_condition_16741 = glam_release!(_push_pull_condition_16741, glam_args)
                                    _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_16717, 0), ))
                                    _short_circuit_18029 = Finch.ShortCircuitScalar{Inf, Float64}()
                                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_dff8e62b21cc453e824eff749f7acb9c(__active_16666_alt_16677, _G_T_16717, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, _D_reached_16648, _short_circuit_18029, finch_size(__active_16666_alt_16677, 0), finch_size(_G_T_16717, 0))
                                    _short_circuit_18029 = glam_release!(_short_circuit_18029, glam_args)
                                else
                                    _push_pull_condition_16741 = glam_release!(_push_pull_condition_16741, glam_args)
                                    _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_69acaa8c852c4310a1f3ae7ce8551be1(__active_16666_alt_16677, G, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _D_reached_16648, finch_size(__active_16666_alt_16677, 0), finch_size(G, 1))
                                end
                            end
                            _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_16645 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16650 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _condition_16650, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_418a4a201337463b83d547e2bff87c43(D, _D_reached_16648, _lo_16646, _hi_16647, _D_bucket_prev_16633, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _start_16631, G, _D_bucket_16632, _count_16645, _condition_16650, finch_size(D, 0), finch_size(_D_reached_16648, 0), finch_size(_D_bucket_16632, 0))
                            _D_reached_16648 = glam_release!(_D_reached_16648, glam_args)
                            _count_16645 = glam_release!(_count_16645, glam_args)
                        end
                        _condition_16650 = glam_release!(_condition_16650, glam_args)
                        break
                    end
                    _condition_16650 = glam_release!(_condition_16650, glam_args)
                    __active_16666_in_alt_16684 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_alt_16684, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _start_16631, D, G, ) = kernel_25cc490bbb91435abe32e5645ac3a5e4(__active_16666_in_dense_16679, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _start_16631, D, G, __active_16666_in_alt_16684)
                    __active_16666_in_dense_16679 = glam_release!(__active_16666_in_dense_16679, glam_args)
                    _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                    _D_bucket_prev_16633 = glam_release!(_D_bucket_prev_16633, glam_args)
                    _hi_16647 = glam_release!(_hi_16647, glam_args)
                    _lo_16646 = glam_release!(_lo_16646, glam_args)
                    if __active_16666_in_alt_16684[]
                        __active_16666_in_alt_16684 = glam_release!(__active_16666_in_alt_16684, glam_args)
                        _active_16666 = glam_release!(_active_16666, glam_args)
                        _active_16666 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16666_alt_16677, 0), ))
                        (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _start_16631, D, G, ) = kernel_a55b08f1158d4fc1b657848f7472dd2a(__active_16666_alt_16677, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _G_T_16717, _G_stored_16719, _bucket_16643, _delta_16630, _start_16631, D, G, _active_16666, finch_size(__active_16666_alt_16677, 0))
                        __active_16666_alt_16677 = glam_release!(__active_16666_alt_16677, glam_args)
                    else
                        __active_16666_in_alt_16684 = glam_release!(__active_16666_in_alt_16684, glam_args)
                        __active_16666_alt_16677 = glam_release!(__active_16666_alt_16677, glam_args)
                    end
                    break
                end
                _condition_16650 = glam_release!(_condition_16650, glam_args)
                _remaining_16644 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16651 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _condition_16651, _delta_16630, _start_16631, D, G, ) = kernel_7b3a592e760a49e69db6733581fc9552(_bucket_16643, D, _start_16631, _delta_16630, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _G_T_16717, _G_stored_16719, _active_16666, G, _remaining_16644, _condition_16651, finch_size(D, 0))
                _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                _hi_16647 = glam_release!(_hi_16647, glam_args)
                _lo_16646 = glam_release!(_lo_16646, glam_args)
                _remaining_16644 = glam_release!(_remaining_16644, glam_args)
            end
            _condition_16651 = glam_release!(_condition_16651, glam_args)
            __G_T_16717_stored_16718 = glam_release!(__G_T_16717_stored_16718, glam_args)
            __G_T_16723_stored_16724 = glam_release!(__G_T_16723_stored_16724, glam_args)
            __G_T_16729_stored_16730 = glam_release!(__G_T_16729_stored_16730, glam_args)
            __G_T_16735_stored_16737 = glam_release!(__G_T_16735_stored_16737, glam_args)
            _G_T_16717 = glam_release!(_G_T_16717, glam_args)
            _G_stored_16719 = glam_release!(_G_stored_16719, glam_args)
            _active_16666 = glam_release!(_active_16666, glam_args)
            _bucket_16643 = glam_release!(_bucket_16643, glam_args)
            _delta_16630 = glam_release!(_delta_16630, glam_args)
            _start_16631 = glam_release!(_start_16631, glam_args)
        else
            _condition_16663 = glam_release!(_condition_16663, glam_args)
            _G_L_16636 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_16639 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_16652 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_16653 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_16662 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_16639, _G_L_16636, _bucket_16652, _condition_16662, _delta_16630, _start_16631, D, ) = kernel_0e8a3c99ab32444dbdd4f58faeb081c6(_delta_16630, G, _start_16631, D, _G_L_16636, _G_H_16639, _bucket_16652, _remaining_16653, _condition_16662, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
            _remaining_16653 = glam_release!(_remaining_16653, glam_args)
            while _condition_16662[]
                _condition_16662 = glam_release!(_condition_16662, glam_args)
                _lo_16655 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16656 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_16632, _G_H_16639, _G_L_16636, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_85988924f0be4c56a75dad44cfd2140f(_start_16631, _bucket_16652, _delta_16630, D, _G_H_16639, _G_L_16636, _lo_16655, _hi_16656, _D_bucket_16632, _count_16654, _condition_16661, finch_size(D, 0), finch_size(_D_bucket_16632, 0))
                _count_16654 = glam_release!(_count_16654, glam_args)
                while _condition_16661[]
                    _condition_16661 = glam_release!(_condition_16661, glam_args)
                    _D_bucket_prev_16633 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16632, 0), ))
                    _init_arg_16674 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _init_arg_16674, _lo_16655, _start_16631, D, ) = kernel_ed7b74cc1be64c27b3a176831fd6b127(_D_bucket_16632, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _D_bucket_prev_16633, _init_arg_16674, finch_size(_D_bucket_16632, 0))
                    _active_16667 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16674[]))), Int(_init_arg_16674[])))
                    _init_arg_16674 = glam_release!(_init_arg_16674, glam_args)
                    _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16632, 0), ))
                    _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_16686 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _init_arg_16686, _lo_16655, _start_16631, D, ) = kernel_15994d44de6b45368ce2b706e682b2ac(_D_bucket_16632, _G_L_16636, D, _lo_16655, _hi_16656, _D_bucket_prev_16633, _active_16667, _G_H_16639, _bucket_16652, _delta_16630, _start_16631, _D_reached_16657, _count_16654, _condition_16661, _init_arg_16686, finch_size(_D_bucket_16632, 0), finch_size(_G_L_16636, 1), finch_size(D, 0), finch_size(_D_reached_16657, 0))
                    _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                    _active_16667 = glam_release!(_active_16667, glam_args)
                    _count_16654 = glam_release!(_count_16654, glam_args)
                    __active_16667_alt_16685 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16686[]))), Int(_init_arg_16686[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16686[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_16686 = glam_release!(_init_arg_16686, glam_args)
                    __active_16667_in_dense_16687 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16667_alt_16685, __active_16667_in_dense_16687, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_399e4688f0854c38a466df090bc72800(__active_16667_alt_16685, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_dense_16687)
                    while _condition_16661[]
                        _condition_16661 = glam_release!(_condition_16661, glam_args)
                        _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16633, 0), ))
                        _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16633, 0), ))
                        _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_16667_alt_16685, __active_16667_in_dense_16687, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_c96eb776dd644238950805f6d9ee0e1b(_D_bucket_prev_16633, _D_bucket_16632, _G_L_16636, D, _lo_16655, _hi_16656, __active_16667_alt_16685, __active_16667_in_dense_16687, _G_H_16639, _bucket_16652, _delta_16630, _start_16631, _active_16667, _D_reached_16657, _count_16654, _condition_16661, finch_size(_D_bucket_prev_16633, 0), finch_size(_D_bucket_16632, 0), finch_size(_G_L_16636, 1), finch_size(D, 0), finch_size(_active_16667, 0), finch_size(_D_reached_16657, 0))
                        _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                        _count_16654 = glam_release!(_count_16654, glam_args)
                        while _condition_16661[]
                            _condition_16661 = glam_release!(_condition_16661, glam_args)
                            if __active_16667_in_dense_16687[]
                                __active_16667_in_dense_16687 = glam_release!(__active_16667_in_dense_16687, glam_args)
                                _active_16667 = glam_release!(_active_16667, glam_args)
                                _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16633, 0), ))
                                __active_16667_nnz_16690 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                __active_16667_use_dense_16688 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_16667_to_sparse_16689 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16667_alt_16685, __active_16667_to_sparse_16689, __active_16667_use_dense_16688, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_d1043c2e33a54f9bb0fccb7e4c2e72cf(_D_bucket_prev_16633, _D_bucket_16632, __active_16667_alt_16685, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, __active_16667_nnz_16690, __active_16667_use_dense_16688, __active_16667_to_sparse_16689, finch_size(_D_bucket_prev_16633, 0), finch_size(_active_16667, 0))
                                __active_16667_nnz_16690 = glam_release!(__active_16667_nnz_16690, glam_args)
                                if __active_16667_to_sparse_16689[]
                                    __active_16667_to_sparse_16689 = glam_release!(__active_16667_to_sparse_16689, glam_args)
                                    __active_16667_alt_16685 = glam_release!(__active_16667_alt_16685, glam_args)
                                    __active_16667_alt_16685 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16667, 0), ))
                                    (__active_16667_alt_16685, __active_16667_use_dense_16688, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_7390989bfce7473f8a8f4f4ad872f93e(_active_16667, __active_16667_use_dense_16688, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_alt_16685, finch_size(_active_16667, 0))
                                else
                                    __active_16667_to_sparse_16689 = glam_release!(__active_16667_to_sparse_16689, glam_args)
                                end
                            else
                                __active_16667_in_dense_16687 = glam_release!(__active_16667_in_dense_16687, glam_args)
                                __active_16667_alt_16685 = glam_release!(__active_16667_alt_16685, glam_args)
                                __active_16667_alt_16685 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16633, 0), ))
                                (__active_16667_alt_16685, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_20e108c30be149da8d82333937f81e1f(_D_bucket_prev_16633, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_alt_16685, finch_size(_D_bucket_prev_16633, 0))
                                __active_16667_stored_16691 = glam_dimension_size(__active_16667_alt_16685, 0)
                                __active_16667_use_dense_16688 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16667_alt_16685, __active_16667_use_dense_16688, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_67a33e2569314c908afe1f87091400cf(__active_16667_stored_16691, __active_16667_alt_16685, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_use_dense_16688)
                                __active_16667_stored_16691 = glam_release!(__active_16667_stored_16691, glam_args)
                                if __active_16667_use_dense_16688[]
                                    _active_16667 = glam_release!(_active_16667, glam_args)
                                    _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16667_alt_16685, 0), ))
                                    (__active_16667_alt_16685, __active_16667_use_dense_16688, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_9ef7d9d0f6054c04ab9c74be244f880f(__active_16667_alt_16685, __active_16667_use_dense_16688, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, finch_size(__active_16667_alt_16685, 0))
                                end
                            end
                            __active_16667_in_dense_16687 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16667_alt_16685, __active_16667_in_dense_16687, __active_16667_use_dense_16688, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_5a2e7c1d1e7449f890e7038b74336ccf(__active_16667_use_dense_16688, __active_16667_alt_16685, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_dense_16687)
                            if __active_16667_use_dense_16688[]
                                __active_16667_use_dense_16688 = glam_release!(__active_16667_use_dense_16688, glam_args)
                                _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16636, 1), ))
                                (__active_16667_alt_16685, __active_16667_in_dense_16687, _D_bucket_prev_16633, _D_reached_16657, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_a16ba2089f1e4259868b3c600c9be81d(_active_16667, _D_bucket_16632, _D_bucket_prev_16633, _G_L_16636, __active_16667_alt_16685, __active_16667_in_dense_16687, _G_H_16639, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _D_reached_16657, finch_size(_active_16667, 0), finch_size(_G_L_16636, 1))
                                _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                            else
                                __active_16667_use_dense_16688 = glam_release!(__active_16667_use_dense_16688, glam_args)
                                _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16636, 1), ))
                                (__active_16667_alt_16685, __active_16667_in_dense_16687, _D_bucket_prev_16633, _D_reached_16657, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_c1901bf93f824afa95edcb5ba02d5e53(__active_16667_alt_16685, _D_bucket_16632, _D_bucket_prev_16633, _G_L_16636, __active_16667_in_dense_16687, _G_H_16639, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _D_reached_16657, finch_size(__active_16667_alt_16685, 0), finch_size(_G_L_16636, 1))
                                _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                            end
                            _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16667_alt_16685, __active_16667_in_dense_16687, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_a1862c8d0ad348e6ac65bd7101880025(D, _D_reached_16657, _lo_16655, _hi_16656, _D_bucket_prev_16633, __active_16667_alt_16685, __active_16667_in_dense_16687, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _start_16631, _D_bucket_16632, _count_16654, _condition_16661, finch_size(D, 0), finch_size(_D_reached_16657, 0), finch_size(_D_bucket_16632, 0))
                            _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                            _count_16654 = glam_release!(_count_16654, glam_args)
                        end
                        _condition_16661 = glam_release!(_condition_16661, glam_args)
                        break
                    end
                    _condition_16661 = glam_release!(_condition_16661, glam_args)
                    __active_16667_in_alt_16692 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16667_in_alt_16692, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_fa3cb71f13b443a88959adfba9e3d191(__active_16667_in_dense_16687, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_alt_16692)
                    __active_16667_alt_16685 = glam_release!(__active_16667_alt_16685, glam_args)
                    __active_16667_in_dense_16687 = glam_release!(__active_16667_in_dense_16687, glam_args)
                    _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                    _D_bucket_prev_16633 = glam_release!(_D_bucket_prev_16633, glam_args)
                    _active_16667 = glam_release!(_active_16667, glam_args)
                    if __active_16667_in_alt_16692[]
                        __active_16667_in_alt_16692 = glam_release!(__active_16667_in_alt_16692, glam_args)
                    else
                        __active_16667_in_alt_16692 = glam_release!(__active_16667_in_alt_16692, glam_args)
                    end
                    break
                end
                _condition_16661 = glam_release!(_condition_16661, glam_args)
                _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_16632_prev_16668 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _init_arg_16675 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_16632_prev_16668, _D_bucket_16632, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _init_arg_16675, _start_16631, D, ) = kernel_f545ac8fde7b4167afa3e87c4301a28b(D, _lo_16655, _hi_16656, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _start_16631, _D_bucket_16632, __D_bucket_16632_prev_16668, _init_arg_16675, finch_size(D, 0), finch_size(_D_bucket_16632, 0))
                _hi_16656 = glam_release!(_hi_16656, glam_args)
                _lo_16655 = glam_release!(_lo_16655, glam_args)
                _active_16669 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16675[]))), Int(_init_arg_16675[])))
                _init_arg_16675 = glam_release!(_init_arg_16675, glam_args)
                _D_reached_heavy_16659 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_16639, 1), ))
                _remaining_16653 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16662 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_16673 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_16632_prev_16668, _G_H_16639, _G_L_16636, _active_16669, _bucket_16652, _condition_16662, _delta_16630, _init_arg_16673, _start_16631, D, ) = kernel_5374206c432144b2a80ae227e3ff12b7(_D_bucket_16632, _G_H_16639, D, _bucket_16652, _start_16631, _delta_16630, __D_bucket_16632_prev_16668, _G_L_16636, _active_16669, _D_reached_heavy_16659, _remaining_16653, _condition_16662, _init_arg_16673, finch_size(_D_bucket_16632, 0), finch_size(_G_H_16639, 1), finch_size(D, 0), finch_size(_D_reached_heavy_16659, 0))
                _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                _D_reached_heavy_16659 = glam_release!(_D_reached_heavy_16659, glam_args)
                _remaining_16653 = glam_release!(_remaining_16653, glam_args)
                _active_16667 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16673[]))), Int(_init_arg_16673[])))
                _init_arg_16673 = glam_release!(_init_arg_16673, glam_args)
                _init_arg_16702 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_16632_prev_16668, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16662, _delta_16630, _init_arg_16702, _start_16631, D, ) = kernel_492d82c46c2f4c138b50ef3103862de9(_active_16669, __D_bucket_16632_prev_16668, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16662, _delta_16630, _start_16631, D, _init_arg_16702)
                _active_16669 = glam_release!(_active_16669, glam_args)
                __active_16669_alt_16701 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16702[]))), Int(_init_arg_16702[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16702[])), Finch.PlusOneVector(Int64[])))
                _init_arg_16702 = glam_release!(_init_arg_16702, glam_args)
                __active_16669_in_dense_16703 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16662, _delta_16630, _start_16631, D, ) = kernel_d9332c9974cd402497fa0f43d87ee890(__D_bucket_16632_prev_16668, __active_16669_alt_16701, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16662, _delta_16630, _start_16631, D, __active_16669_in_dense_16703)
                while _condition_16662[]
                    _condition_16662 = glam_release!(_condition_16662, glam_args)
                    _lo_16655 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_16656 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_9cbd9f3e82444341ab4dce7f15822ebc(_start_16631, _bucket_16652, _delta_16630, D, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _lo_16655, _hi_16656, _D_bucket_16632, _count_16654, _condition_16661, finch_size(D, 0), finch_size(_D_bucket_16632, 0))
                    _count_16654 = glam_release!(_count_16654, glam_args)
                    while _condition_16661[]
                        _condition_16661 = glam_release!(_condition_16661, glam_args)
                        _D_bucket_prev_16633 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16632, 0), ))
                        _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16632, 0), ))
                        _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_16694 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _D_bucket_prev_16633, _D_bucket_16632 = _D_bucket_16632, _D_bucket_prev_16633
                        (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _init_arg_16694, _lo_16655, _start_16631, D, ) = kernel_10a28f8bb540468abffbc45539550c33(_D_bucket_16632, _G_L_16636, D, _lo_16655, _hi_16656, _active_16667, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _bucket_16652, _delta_16630, _start_16631, _D_bucket_prev_16633, _D_reached_16657, _count_16654, _condition_16661, _init_arg_16694, finch_size(_D_bucket_16632, 0), finch_size(_G_L_16636, 1), finch_size(D, 0), finch_size(_D_bucket_prev_16633, 0), finch_size(_D_reached_16657, 0))
                        _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                        _count_16654 = glam_release!(_count_16654, glam_args)
                        __active_16667_alt_16693 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16694[]))), Int(_init_arg_16694[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16694[])), Finch.PlusOneVector(Int64[])))
                        _init_arg_16694 = glam_release!(_init_arg_16694, glam_args)
                        __active_16667_in_dense_16695 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_fd4fc86550e44bd2a55313d5549ab4a5(__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_dense_16695)
                        while _condition_16661[]
                            _condition_16661 = glam_release!(_condition_16661, glam_args)
                            _active_16667 = glam_release!(_active_16667, glam_args)
                            _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16633, 0), ))
                            _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16633, 0), ))
                            _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_819027a2fc4246ad983a419c1c41da53(_D_bucket_prev_16633, _D_bucket_16632, _G_L_16636, D, _lo_16655, _hi_16656, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _bucket_16652, _delta_16630, _start_16631, _active_16667, _D_reached_16657, _count_16654, _condition_16661, finch_size(_D_bucket_prev_16633, 0), finch_size(_D_bucket_16632, 0), finch_size(_G_L_16636, 1), finch_size(D, 0), finch_size(_active_16667, 0), finch_size(_D_reached_16657, 0))
                            _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                            _count_16654 = glam_release!(_count_16654, glam_args)
                            while _condition_16661[]
                                _condition_16661 = glam_release!(_condition_16661, glam_args)
                                if __active_16667_in_dense_16695[]
                                    __active_16667_in_dense_16695 = glam_release!(__active_16667_in_dense_16695, glam_args)
                                    _active_16667 = glam_release!(_active_16667, glam_args)
                                    _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16633, 0), ))
                                    __active_16667_nnz_16698 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    __active_16667_use_dense_16696 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_16667_to_sparse_16697 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_to_sparse_16697, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_187373b582a24221889d31bfe816ecda(_D_bucket_prev_16633, _D_bucket_16632, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, __active_16667_nnz_16698, __active_16667_use_dense_16696, __active_16667_to_sparse_16697, finch_size(_D_bucket_prev_16633, 0), finch_size(_active_16667, 0))
                                    __active_16667_nnz_16698 = glam_release!(__active_16667_nnz_16698, glam_args)
                                    if __active_16667_to_sparse_16697[]
                                        __active_16667_to_sparse_16697 = glam_release!(__active_16667_to_sparse_16697, glam_args)
                                        __active_16667_alt_16693 = glam_release!(__active_16667_alt_16693, glam_args)
                                        __active_16667_alt_16693 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16667, 0), ))
                                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_1d754ea87d0642c89bbdc9a16c3ea4d9(_active_16667, __D_bucket_16632_prev_16668, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_alt_16693, finch_size(_active_16667, 0))
                                    else
                                        __active_16667_to_sparse_16697 = glam_release!(__active_16667_to_sparse_16697, glam_args)
                                    end
                                else
                                    __active_16667_in_dense_16695 = glam_release!(__active_16667_in_dense_16695, glam_args)
                                    __active_16667_alt_16693 = glam_release!(__active_16667_alt_16693, glam_args)
                                    __active_16667_alt_16693 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16633, 0), ))
                                    (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_707a453e10834defb2d19d0f928130bd(_D_bucket_prev_16633, _D_bucket_16632, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_alt_16693, finch_size(_D_bucket_prev_16633, 0))
                                    __active_16667_stored_16699 = glam_dimension_size(__active_16667_alt_16693, 0)
                                    __active_16667_use_dense_16696 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_202ffeaaba3f48f7b992612eea9a311f(__active_16667_stored_16699, __active_16667_alt_16693, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_use_dense_16696)
                                    __active_16667_stored_16699 = glam_release!(__active_16667_stored_16699, glam_args)
                                    if __active_16667_use_dense_16696[]
                                        _active_16667 = glam_release!(_active_16667, glam_args)
                                        _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16667_alt_16693, 0), ))
                                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_769ac6112e124f59a3ac39e8a7b921c0(__active_16667_alt_16693, __D_bucket_16632_prev_16668, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, finch_size(__active_16667_alt_16693, 0))
                                    end
                                end
                                __active_16667_in_dense_16695 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_c4729541a39c4ea78cc170fa9e5cb2cc(__active_16667_use_dense_16696, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_dense_16695)
                                if __active_16667_use_dense_16696[]
                                    __active_16667_use_dense_16696 = glam_release!(__active_16667_use_dense_16696, glam_args)
                                    _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16636, 1), ))
                                    (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_prev_16633, _D_reached_16657, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_b516399a9f8049b0a052f732acbe7a63(_active_16667, _D_bucket_16632, _D_bucket_prev_16633, _G_L_16636, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _D_reached_16657, finch_size(_active_16667, 0), finch_size(_G_L_16636, 1))
                                    _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                                else
                                    __active_16667_use_dense_16696 = glam_release!(__active_16667_use_dense_16696, glam_args)
                                    _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16636, 1), ))
                                    (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_prev_16633, _D_reached_16657, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_20f098631bab419fb0695e3678e0d317(__active_16667_alt_16693, _D_bucket_16632, _D_bucket_prev_16633, _G_L_16636, __D_bucket_16632_prev_16668, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _D_reached_16657, finch_size(__active_16667_alt_16693, 0), finch_size(_G_L_16636, 1))
                                    _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                                end
                                _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_dfecf5924e6040c9879e4760a035e12e(D, _D_reached_16657, _lo_16655, _hi_16656, _D_bucket_prev_16633, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _start_16631, _D_bucket_16632, _count_16654, _condition_16661, finch_size(D, 0), finch_size(_D_reached_16657, 0), finch_size(_D_bucket_16632, 0))
                                _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                                _count_16654 = glam_release!(_count_16654, glam_args)
                            end
                            _condition_16661 = glam_release!(_condition_16661, glam_args)
                            break
                        end
                        _condition_16661 = glam_release!(_condition_16661, glam_args)
                        __active_16667_in_alt_16700 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_alt_16700, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_623f2af1dc2c414eabe6532c68fba341(__active_16667_in_dense_16695, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_alt_16700)
                        __active_16667_in_dense_16695 = glam_release!(__active_16667_in_dense_16695, glam_args)
                        _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                        _D_bucket_prev_16633 = glam_release!(_D_bucket_prev_16633, glam_args)
                        if __active_16667_in_alt_16700[]
                            __active_16667_in_alt_16700 = glam_release!(__active_16667_in_alt_16700, glam_args)
                            _active_16667 = glam_release!(_active_16667, glam_args)
                            _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16667_alt_16693, 0), ))
                            (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_534241c3228b42fc9df6a11730051e9c(__active_16667_alt_16693, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, finch_size(__active_16667_alt_16693, 0))
                            __active_16667_alt_16693 = glam_release!(__active_16667_alt_16693, glam_args)
                        else
                            __active_16667_in_alt_16700 = glam_release!(__active_16667_in_alt_16700, glam_args)
                            __active_16667_alt_16693 = glam_release!(__active_16667_alt_16693, glam_args)
                        end
                        break
                    end
                    _condition_16661 = glam_release!(_condition_16661, glam_args)
                    _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                    _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _active_16669 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_heavy_16659 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _remaining_16653 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16662 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16662, _delta_16630, _start_16631, D, ) = kernel_7aa4e1beb0b3413eb00373918e75edc2(D, _lo_16655, _hi_16656, __D_bucket_16632_prev_16668, _G_H_16639, _bucket_16652, _start_16631, _delta_16630, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_L_16636, _active_16667, _D_bucket_16632, _active_16669, _D_reached_heavy_16659, _remaining_16653, _condition_16662, finch_size(D, 0), finch_size(__D_bucket_16632_prev_16668, 0), finch_size(_G_H_16639, 1), finch_size(_active_16669, 0), finch_size(_D_reached_heavy_16659, 0))
                    _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                    _D_reached_heavy_16659 = glam_release!(_D_reached_heavy_16659, glam_args)
                    _hi_16656 = glam_release!(_hi_16656, glam_args)
                    _lo_16655 = glam_release!(_lo_16655, glam_args)
                    _remaining_16653 = glam_release!(_remaining_16653, glam_args)
                    while _condition_16662[]
                        _condition_16662 = glam_release!(_condition_16662, glam_args)
                        _lo_16655 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_16656 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_8ae0865316fd4e3b97476a595ef8a43a(_start_16631, _bucket_16652, _delta_16630, D, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _lo_16655, _hi_16656, _D_bucket_16632, _count_16654, _condition_16661, finch_size(D, 0), finch_size(_D_bucket_16632, 0))
                        _count_16654 = glam_release!(_count_16654, glam_args)
                        while _condition_16661[]
                            _condition_16661 = glam_release!(_condition_16661, glam_args)
                            _D_bucket_prev_16633 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16632, 0), ))
                            _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16632, 0), ))
                            _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_16694 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _D_bucket_prev_16633, _D_bucket_16632 = _D_bucket_16632, _D_bucket_prev_16633
                            (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _init_arg_16694, _lo_16655, _start_16631, D, ) = kernel_a473d3d6046240ebb4cf661e783b5d91(_D_bucket_16632, _G_L_16636, D, _lo_16655, _hi_16656, _active_16667, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _active_16669, _bucket_16652, _delta_16630, _start_16631, _D_bucket_prev_16633, _D_reached_16657, _count_16654, _condition_16661, _init_arg_16694, finch_size(_D_bucket_16632, 0), finch_size(_G_L_16636, 1), finch_size(D, 0), finch_size(_D_bucket_prev_16633, 0), finch_size(_D_reached_16657, 0))
                            _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                            _count_16654 = glam_release!(_count_16654, glam_args)
                            __active_16667_alt_16693 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16694[]))), Int(_init_arg_16694[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16694[])), Finch.PlusOneVector(Int64[])))
                            _init_arg_16694 = glam_release!(_init_arg_16694, glam_args)
                            __active_16667_in_dense_16695 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_c2e71f9a9dec45b1b9b54348c371e665(__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_dense_16695)
                            while _condition_16661[]
                                _condition_16661 = glam_release!(_condition_16661, glam_args)
                                _active_16667 = glam_release!(_active_16667, glam_args)
                                _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16633, 0), ))
                                _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16633, 0), ))
                                _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_f88f618883404a40b957fd76791ff613(_D_bucket_prev_16633, _D_bucket_16632, _G_L_16636, D, _lo_16655, _hi_16656, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _active_16669, _bucket_16652, _delta_16630, _start_16631, _active_16667, _D_reached_16657, _count_16654, _condition_16661, finch_size(_D_bucket_prev_16633, 0), finch_size(_D_bucket_16632, 0), finch_size(_G_L_16636, 1), finch_size(D, 0), finch_size(_active_16667, 0), finch_size(_D_reached_16657, 0))
                                _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                                _count_16654 = glam_release!(_count_16654, glam_args)
                                while _condition_16661[]
                                    _condition_16661 = glam_release!(_condition_16661, glam_args)
                                    if __active_16667_in_dense_16695[]
                                        __active_16667_in_dense_16695 = glam_release!(__active_16667_in_dense_16695, glam_args)
                                        _active_16667 = glam_release!(_active_16667, glam_args)
                                        _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16633, 0), ))
                                        __active_16667_nnz_16698 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                        __active_16667_use_dense_16696 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_16667_to_sparse_16697 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_to_sparse_16697, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_befd80d3efa4433ab17b0f5266a69d01(_D_bucket_prev_16633, _D_bucket_16632, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, __active_16667_nnz_16698, __active_16667_use_dense_16696, __active_16667_to_sparse_16697, finch_size(_D_bucket_prev_16633, 0), finch_size(_active_16667, 0))
                                        __active_16667_nnz_16698 = glam_release!(__active_16667_nnz_16698, glam_args)
                                        if __active_16667_to_sparse_16697[]
                                            __active_16667_to_sparse_16697 = glam_release!(__active_16667_to_sparse_16697, glam_args)
                                            __active_16667_alt_16693 = glam_release!(__active_16667_alt_16693, glam_args)
                                            __active_16667_alt_16693 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16667, 0), ))
                                            (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_00d676371e084d35ada72ed0d5dd4e75(_active_16667, __D_bucket_16632_prev_16668, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_alt_16693, finch_size(_active_16667, 0))
                                        else
                                            __active_16667_to_sparse_16697 = glam_release!(__active_16667_to_sparse_16697, glam_args)
                                        end
                                    else
                                        __active_16667_in_dense_16695 = glam_release!(__active_16667_in_dense_16695, glam_args)
                                        __active_16667_alt_16693 = glam_release!(__active_16667_alt_16693, glam_args)
                                        __active_16667_alt_16693 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16633, 0), ))
                                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_4606b183d41d43e6829135c2e09ee29c(_D_bucket_prev_16633, _D_bucket_16632, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_alt_16693, finch_size(_D_bucket_prev_16633, 0))
                                        __active_16667_stored_16699 = glam_dimension_size(__active_16667_alt_16693, 0)
                                        __active_16667_use_dense_16696 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_3501c8ec36be484eb5aae5903a4b5dad(__active_16667_stored_16699, __active_16667_alt_16693, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_use_dense_16696)
                                        __active_16667_stored_16699 = glam_release!(__active_16667_stored_16699, glam_args)
                                        if __active_16667_use_dense_16696[]
                                            _active_16667 = glam_release!(_active_16667, glam_args)
                                            _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16667_alt_16693, 0), ))
                                            (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_cb7993efcab043ea92621b62912e3f37(__active_16667_alt_16693, __D_bucket_16632_prev_16668, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, finch_size(__active_16667_alt_16693, 0))
                                        end
                                    end
                                    __active_16667_in_dense_16695 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_4481d1fca3cf49a784dd0e37c3975264(__active_16667_use_dense_16696, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_dense_16695)
                                    if __active_16667_use_dense_16696[]
                                        __active_16667_use_dense_16696 = glam_release!(__active_16667_use_dense_16696, glam_args)
                                        _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16636, 1), ))
                                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_prev_16633, _D_reached_16657, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_039821cbfbb14381af53afa7ea72aa54(_active_16667, _D_bucket_16632, _D_bucket_prev_16633, _G_L_16636, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _D_reached_16657, finch_size(_active_16667, 0), finch_size(_G_L_16636, 1))
                                        _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                                    else
                                        __active_16667_use_dense_16696 = glam_release!(__active_16667_use_dense_16696, glam_args)
                                        _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16636, 1), ))
                                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_prev_16633, _D_reached_16657, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_c2bb057421e94ce195fb84352c71592a(__active_16667_alt_16693, _D_bucket_16632, _D_bucket_prev_16633, _G_L_16636, __D_bucket_16632_prev_16668, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _D_reached_16657, finch_size(__active_16667_alt_16693, 0), finch_size(_G_L_16636, 1))
                                        _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                                    end
                                    _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                    _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_c6f6726a34a9415ba94f134ddff8bfdf(D, _D_reached_16657, _lo_16655, _hi_16656, _D_bucket_prev_16633, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, _D_bucket_16632, _count_16654, _condition_16661, finch_size(D, 0), finch_size(_D_reached_16657, 0), finch_size(_D_bucket_16632, 0))
                                    _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                                    _count_16654 = glam_release!(_count_16654, glam_args)
                                end
                                _condition_16661 = glam_release!(_condition_16661, glam_args)
                                break
                            end
                            _condition_16661 = glam_release!(_condition_16661, glam_args)
                            __active_16667_in_alt_16700 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_alt_16700, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_472b9663944849ae8c8d950d23b58d03(__active_16667_in_dense_16695, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_alt_16700)
                            __active_16667_in_dense_16695 = glam_release!(__active_16667_in_dense_16695, glam_args)
                            _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                            _D_bucket_prev_16633 = glam_release!(_D_bucket_prev_16633, glam_args)
                            if __active_16667_in_alt_16700[]
                                __active_16667_in_alt_16700 = glam_release!(__active_16667_in_alt_16700, glam_args)
                                _active_16667 = glam_release!(_active_16667, glam_args)
                                _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16667_alt_16693, 0), ))
                                (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_82135a5ad1c64ac28c3bf45cfc6bf34a(__active_16667_alt_16693, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, finch_size(__active_16667_alt_16693, 0))
                                __active_16667_alt_16693 = glam_release!(__active_16667_alt_16693, glam_args)
                            else
                                __active_16667_in_alt_16700 = glam_release!(__active_16667_in_alt_16700, glam_args)
                                __active_16667_alt_16693 = glam_release!(__active_16667_alt_16693, glam_args)
                            end
                            break
                        end
                        _condition_16661 = glam_release!(_condition_16661, glam_args)
                        _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                        _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_00b4983b86f94ebc98a2be5479f6d98e(D, _lo_16655, _hi_16656, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, _D_bucket_16632, finch_size(D, 0))
                        _hi_16656 = glam_release!(_hi_16656, glam_args)
                        _lo_16655 = glam_release!(_lo_16655, glam_args)
                        if __active_16669_in_dense_16703[]
                            __active_16669_in_dense_16703 = glam_release!(__active_16669_in_dense_16703, glam_args)
                            _active_16669 = glam_release!(_active_16669, glam_args)
                            _active_16669 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_16632_prev_16668, 0), ))
                            __active_16669_nnz_16706 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            __active_16669_use_dense_16704 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_16669_to_sparse_16705 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_to_sparse_16705, __active_16669_use_dense_16704, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_6b455b1d2f564c73bf7637ae500e383d(__D_bucket_16632_prev_16668, _D_bucket_16632, __active_16669_alt_16701, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _start_16631, D, _active_16669, __active_16669_nnz_16706, __active_16669_use_dense_16704, __active_16669_to_sparse_16705, finch_size(__D_bucket_16632_prev_16668, 0), finch_size(_active_16669, 0))
                            __active_16669_nnz_16706 = glam_release!(__active_16669_nnz_16706, glam_args)
                            if __active_16669_to_sparse_16705[]
                                __active_16669_to_sparse_16705 = glam_release!(__active_16669_to_sparse_16705, glam_args)
                                __active_16669_alt_16701 = glam_release!(__active_16669_alt_16701, glam_args)
                                __active_16669_alt_16701 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16669, 0), ))
                                (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_use_dense_16704, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_5fab9b8dbe404f8e830e608b7c079eab(_active_16669, __D_bucket_16632_prev_16668, __active_16669_use_dense_16704, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _start_16631, D, __active_16669_alt_16701, finch_size(_active_16669, 0))
                            else
                                __active_16669_to_sparse_16705 = glam_release!(__active_16669_to_sparse_16705, glam_args)
                            end
                        else
                            __active_16669_in_dense_16703 = glam_release!(__active_16669_in_dense_16703, glam_args)
                            __active_16669_alt_16701 = glam_release!(__active_16669_alt_16701, glam_args)
                            __active_16669_alt_16701 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_16632_prev_16668, 0), ))
                            (__D_bucket_16632_prev_16668, __active_16669_alt_16701, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_fb765d1efcdb4be48810c13cdfc3d307(__D_bucket_16632_prev_16668, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, __active_16669_alt_16701, finch_size(__D_bucket_16632_prev_16668, 0))
                            __active_16669_stored_16707 = glam_dimension_size(__active_16669_alt_16701, 0)
                            __active_16669_use_dense_16704 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_use_dense_16704, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_dffb110428ca45f99802a2c3e6487db2(__active_16669_stored_16707, __active_16669_alt_16701, __D_bucket_16632_prev_16668, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, __active_16669_use_dense_16704)
                            __active_16669_stored_16707 = glam_release!(__active_16669_stored_16707, glam_args)
                            if __active_16669_use_dense_16704[]
                                _active_16669 = glam_release!(_active_16669, glam_args)
                                _active_16669 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16669_alt_16701, 0), ))
                                (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_use_dense_16704, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_47f04ff9d56a4156a230a64293bd94a1(__active_16669_alt_16701, __D_bucket_16632_prev_16668, __active_16669_use_dense_16704, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _start_16631, D, _active_16669, finch_size(__active_16669_alt_16701, 0))
                            end
                        end
                        __active_16669_in_dense_16703 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, __active_16669_use_dense_16704, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_68a68f3802a446cfba95db4b6ff4c1fc(__active_16669_use_dense_16704, __D_bucket_16632_prev_16668, __active_16669_alt_16701, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, __active_16669_in_dense_16703)
                        if __active_16669_use_dense_16704[]
                            __active_16669_use_dense_16704 = glam_release!(__active_16669_use_dense_16704, glam_args)
                            _D_reached_heavy_16659 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_16639, 1), ))
                            (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_reached_heavy_16659, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_cfabe095953842f2bd50d08064182f8a(_active_16669, _D_bucket_16632, __D_bucket_16632_prev_16668, _G_H_16639, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _start_16631, D, _D_reached_heavy_16659, finch_size(_active_16669, 0), finch_size(_G_H_16639, 1))
                            _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                        else
                            __active_16669_use_dense_16704 = glam_release!(__active_16669_use_dense_16704, glam_args)
                            _D_reached_heavy_16659 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_16639, 1), ))
                            (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_reached_heavy_16659, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_9b7ea094d6ae42bcb7fc6b0ab963dd5b(__active_16669_alt_16701, _D_bucket_16632, __D_bucket_16632_prev_16668, _G_H_16639, __active_16669_in_dense_16703, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, _D_reached_heavy_16659, finch_size(__active_16669_alt_16701, 0), finch_size(_G_H_16639, 1))
                            _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                        end
                        _remaining_16653 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16662 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16662, _delta_16630, _start_16631, D, ) = kernel_012da0d9348b483aa563a0d24be641b7(D, _D_reached_heavy_16659, _bucket_16652, _start_16631, _delta_16630, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _remaining_16653, _condition_16662, finch_size(D, 0), finch_size(_D_reached_heavy_16659, 0))
                        _D_reached_heavy_16659 = glam_release!(_D_reached_heavy_16659, glam_args)
                        _remaining_16653 = glam_release!(_remaining_16653, glam_args)
                    end
                    _condition_16662 = glam_release!(_condition_16662, glam_args)
                    break
                end
                _condition_16662 = glam_release!(_condition_16662, glam_args)
                __active_16669_in_alt_16708 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_16669_in_alt_16708, D, ) = kernel_32ff7f2744dc4b13a9cd98f6f7636c60(__active_16669_in_dense_16703, D, __active_16669_in_alt_16708)
                __D_bucket_16632_prev_16668 = glam_release!(__D_bucket_16632_prev_16668, glam_args)
                __active_16669_alt_16701 = glam_release!(__active_16669_alt_16701, glam_args)
                __active_16669_in_dense_16703 = glam_release!(__active_16669_in_dense_16703, glam_args)
                _G_H_16639 = glam_release!(_G_H_16639, glam_args)
                _G_L_16636 = glam_release!(_G_L_16636, glam_args)
                _active_16667 = glam_release!(_active_16667, glam_args)
                _active_16669 = glam_release!(_active_16669, glam_args)
                _bucket_16652 = glam_release!(_bucket_16652, glam_args)
                _delta_16630 = glam_release!(_delta_16630, glam_args)
                _start_16631 = glam_release!(_start_16631, glam_args)
                if __active_16669_in_alt_16708[]
                    __active_16669_in_alt_16708 = glam_release!(__active_16669_in_alt_16708, glam_args)
                else
                    __active_16669_in_alt_16708 = glam_release!(__active_16669_in_alt_16708, glam_args)
                end
                break
            end
            _condition_16662 = glam_release!(_condition_16662, glam_args)
            _G_H_16639 = glam_release!(_G_H_16639, glam_args)
            _G_L_16636 = glam_release!(_G_L_16636, glam_args)
            _bucket_16652 = glam_release!(_bucket_16652, glam_args)
            _delta_16630 = glam_release!(_delta_16630, glam_args)
            _start_16631 = glam_release!(_start_16631, glam_args)
        end
    else
        _condition_16665 = glam_release!(_condition_16665, glam_args)
        _changed_16769 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_16769, D, G, ) = kernel_e732b7fbec5a493698b10999425f1302(D, G, _changed_16769)
        while _changed_16769[]
            _changed_16769 = glam_release!(_changed_16769, glam_args)
            _D_prev_16670 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_16676 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_16670, _init_arg_16676, D, G, ) = kernel_d226d9c562444d9fb4de34b689440b42(D, G, _D_prev_16670, _init_arg_16676, finch_size(D, 0))
            _active_16671 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16676[]))), Int(_init_arg_16676[])))
            _init_arg_16676 = glam_release!(_init_arg_16676, glam_args)
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_16710 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_16670, _init_arg_16710, D, G, ) = kernel_32a8d4cd3944483b8b20c4370608fcbb(D, G, _active_16671, _D_prev_16670, D_new, _init_arg_16710, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _active_16671 = glam_release!(_active_16671, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_16671_alt_16709 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16710[]))), Int(_init_arg_16710[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16710[])), Finch.PlusOneVector(Int64[])))
            _init_arg_16710 = glam_release!(_init_arg_16710, glam_args)
            __active_16671_in_dense_16711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_16762 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _changed_16762, D, G, ) = kernel_8054d2d704d74ce1a830d94303d33611(__active_16671_alt_16709, _D_prev_16670, D, G, __active_16671_in_dense_16711, _changed_16762)
            while _changed_16762[]
                _changed_16762 = glam_release!(_changed_16762, glam_args)
                _active_16671 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16670, 0), ))
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16670, 0), ))
                (__active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _active_16671, D, G, ) = kernel_f3f4b16c9e774b67bb000ac0be56a1f4(_D_prev_16670, D, G, __active_16671_alt_16709, __active_16671_in_dense_16711, _active_16671, D_new, finch_size(_D_prev_16670, 0), finch_size(G, 1), finch_size(_active_16671, 0), finch_size(D_new, 0))
                D_new = glam_release!(D_new, glam_args)
                _G_T_16742 = glam_transpose(G, (1, 0,))
                _G_stored_16744 = glam_dimension_size(G, 1)
                __G_T_16742_stored_16743 = glam_dimension_size(_G_T_16742, 1)
                __G_T_16748_stored_16750 = glam_dimension_size(_G_T_16742, 1)
                _changed_16755 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, _changed_16755, D, G, ) = kernel_eb34b70b0ac44c508c5b4cd1de87ae0e(__G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, _changed_16755)
                while _changed_16755[]
                    _changed_16755 = glam_release!(_changed_16755, glam_args)
                    __D_prev_16670_prev_16756 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16670, 0), ))
                    (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_5f6630dee7234156abcdaf9edfeceb27(_D_prev_16670, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _G_T_16742, _G_stored_16744, _active_16671, D, G, __D_prev_16670_prev_16756, finch_size(_D_prev_16670, 0))
                    if __active_16671_in_dense_16711[]
                        __active_16671_in_dense_16711 = glam_release!(__active_16671_in_dense_16711, glam_args)
                        _active_16671 = glam_release!(_active_16671, glam_args)
                        _active_16671 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16670, 0), ))
                        __active_16671_nnz_16714 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_16671_use_dense_16712 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_16671_to_sparse_16713 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_to_sparse_16713, __active_16671_use_dense_16712, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_80e64724868140be9e47e16477d06a77(_D_prev_16670, D, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, _G_T_16742, _G_stored_16744, G, _active_16671, __active_16671_nnz_16714, __active_16671_use_dense_16712, __active_16671_to_sparse_16713, finch_size(_D_prev_16670, 0), finch_size(_active_16671, 0))
                        __active_16671_nnz_16714 = glam_release!(__active_16671_nnz_16714, glam_args)
                        if __active_16671_to_sparse_16713[]
                            __active_16671_to_sparse_16713 = glam_release!(__active_16671_to_sparse_16713, glam_args)
                            __active_16671_alt_16709 = glam_release!(__active_16671_alt_16709, glam_args)
                            __active_16671_alt_16709 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16671, 0), ))
                            (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_use_dense_16712, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_7bb2fde48dd44668b8f9440aa330f35b(_active_16671, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_use_dense_16712, _D_prev_16670, _G_T_16742, _G_stored_16744, D, G, __active_16671_alt_16709, finch_size(_active_16671, 0))
                        else
                            __active_16671_to_sparse_16713 = glam_release!(__active_16671_to_sparse_16713, glam_args)
                        end
                    else
                        __active_16671_in_dense_16711 = glam_release!(__active_16671_in_dense_16711, glam_args)
                        __active_16671_alt_16709 = glam_release!(__active_16671_alt_16709, glam_args)
                        __active_16671_alt_16709 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_16670, 0), ))
                        (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_7426ae41b51347f2b69ce416e31764e2(_D_prev_16670, D, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, _G_T_16742, _G_stored_16744, _active_16671, G, __active_16671_alt_16709, finch_size(_D_prev_16670, 0))
                        __active_16671_stored_16715 = glam_dimension_size(__active_16671_alt_16709, 0)
                        __active_16671_use_dense_16712 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_use_dense_16712, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_fab3e68b747e4961b3f65da695eac411(__active_16671_stored_16715, __active_16671_alt_16709, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, __active_16671_use_dense_16712)
                        __active_16671_stored_16715 = glam_release!(__active_16671_stored_16715, glam_args)
                        if __active_16671_use_dense_16712[]
                            _active_16671 = glam_release!(_active_16671, glam_args)
                            _active_16671 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16671_alt_16709, 0), ))
                            (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_use_dense_16712, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_bb1f96b826274e72a5170d1f44dca3be(__active_16671_alt_16709, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_use_dense_16712, _D_prev_16670, _G_T_16742, _G_stored_16744, D, G, _active_16671, finch_size(__active_16671_alt_16709, 0))
                        end
                    end
                    __active_16671_in_dense_16711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, __active_16671_use_dense_16712, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_fe4b1ab78f384193ac411d392ef80756(__active_16671_use_dense_16712, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, __active_16671_in_dense_16711)
                    if __active_16671_use_dense_16712[]
                        __active_16671_use_dense_16712 = glam_release!(__active_16671_use_dense_16712, glam_args)
                        _push_pull_cost_16745 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_16746 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_16747 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, _push_pull_condition_16747, D, G, ) = kernel_2b565968ad124f588e21d8c16a73a407(_active_16671, D, _D_prev_16670, _G_T_16742, __G_T_16742_stored_16743, G, _G_stored_16744, __D_prev_16670_prev_16756, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _push_pull_cost_16745, _push_pull_cost_16746, _push_pull_condition_16747, finch_size(_active_16671, 0))
                        _push_pull_cost_16745 = glam_release!(_push_pull_cost_16745, glam_args)
                        _push_pull_cost_16746 = glam_release!(_push_pull_cost_16746, glam_args)
                        if _push_pull_condition_16747[]
                            _push_pull_condition_16747 = glam_release!(_push_pull_condition_16747, glam_args)
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_16742, 0), ))
                            _short_circuit_21164 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, D_new, G, ) = kernel_dfb688245df64ac2a9f4e1f9fe90c453(_active_16671, _G_T_16742, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_stored_16744, D, G, D_new, _short_circuit_21164, finch_size(_active_16671, 0), finch_size(_G_T_16742, 0))
                            _short_circuit_21164 = glam_release!(_short_circuit_21164, glam_args)
                        else
                            _push_pull_condition_16747 = glam_release!(_push_pull_condition_16747, glam_args)
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, D_new, G, ) = kernel_88a3275643774ca1a415d291acb7b452(_active_16671, G, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, D, D_new, finch_size(_active_16671, 0), finch_size(G, 1))
                        end
                    else
                        __active_16671_use_dense_16712 = glam_release!(__active_16671_use_dense_16712, glam_args)
                        (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_8321990721564337b53f7af3b863d8ac(__active_16671_alt_16709, D, _D_prev_16670, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_in_dense_16711, _G_T_16742, _G_stored_16744, _active_16671, G, finch_size(__active_16671_alt_16709, 0))
                        ___active_16671_alt_16709_stored_16749 = glam_dimension_size(__active_16671_alt_16709, 0)
                        _push_pull_cost_16752 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_16753 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_16754 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, _push_pull_condition_16754, D, G, ) = kernel_dc6621b9712645a491fefc4acdc8cc63(_G_T_16742, ___active_16671_alt_16709_stored_16749, __G_T_16748_stored_16750, G, _G_stored_16744, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _active_16671, D, _push_pull_cost_16752, _push_pull_cost_16753, _push_pull_condition_16754)
                        ___active_16671_alt_16709_stored_16749 = glam_release!(___active_16671_alt_16709_stored_16749, glam_args)
                        _push_pull_cost_16752 = glam_release!(_push_pull_cost_16752, glam_args)
                        _push_pull_cost_16753 = glam_release!(_push_pull_cost_16753, glam_args)
                        if _push_pull_condition_16754[]
                            _push_pull_condition_16754 = glam_release!(_push_pull_condition_16754, glam_args)
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_16742, 0), ))
                            _short_circuit_21278 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, D_new, G, ) = kernel_53b79eee0d0f450ca267024669dc58f6(__active_16671_alt_16709, _G_T_16742, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_in_dense_16711, _D_prev_16670, _G_stored_16744, _active_16671, D, G, D_new, _short_circuit_21278, finch_size(__active_16671_alt_16709, 0), finch_size(_G_T_16742, 0))
                            _short_circuit_21278 = glam_release!(_short_circuit_21278, glam_args)
                        else
                            _push_pull_condition_16754 = glam_release!(_push_pull_condition_16754, glam_args)
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, D_new, G, ) = kernel_d51039bf050243e2b0f44d6f6f467eb7(__active_16671_alt_16709, G, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, D_new, finch_size(__active_16671_alt_16709, 0), finch_size(G, 1))
                        end
                    end
                    __D_prev_16670_changed_16758 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_16761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_16755 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, _changed_16755, D, G, ) = kernel_4aa10fd7111143ff9a0afc3b54c29f07(D, D_new, _D_prev_16670, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _G_T_16742, _G_stored_16744, _active_16671, G, __D_prev_16670_changed_16758, _D_changed_16761, _changed_16755, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_16670, 0))
                    __D_prev_16670_changed_16758 = glam_release!(__D_prev_16670_changed_16758, glam_args)
                    __D_prev_16670_prev_16756 = glam_release!(__D_prev_16670_prev_16756, glam_args)
                    _D_changed_16761 = glam_release!(_D_changed_16761, glam_args)
                    D_new = glam_release!(D_new, glam_args)
                end
                _changed_16755 = glam_release!(_changed_16755, glam_args)
                break
            end
            _changed_16762 = glam_release!(_changed_16762, glam_args)
            __active_16671_in_alt_16716 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_16671_in_alt_16716, D, ) = kernel_32ff7f2744dc4b13a9cd98f6f7636c60(__active_16671_in_dense_16711, D, __active_16671_in_alt_16716)
            __active_16671_alt_16709 = glam_release!(__active_16671_alt_16709, glam_args)
            __active_16671_in_dense_16711 = glam_release!(__active_16671_in_dense_16711, glam_args)
            _D_prev_16670 = glam_release!(_D_prev_16670, glam_args)
            _active_16671 = glam_release!(_active_16671, glam_args)
            if __active_16671_in_alt_16716[]
                __active_16671_in_alt_16716 = glam_release!(__active_16671_in_alt_16716, glam_args)
            else
                __active_16671_in_alt_16716 = glam_release!(__active_16671_in_alt_16716, glam_args)
            end
            break
        end
        _changed_16769 = glam_release!(_changed_16769, glam_args)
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
