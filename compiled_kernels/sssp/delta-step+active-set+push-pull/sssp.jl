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
    Finch.@finch_kernel function kernel_c605fab1e333455c9bd5cc36335fa2eb(v0,v1,v2)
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
    Finch.@finch_kernel function kernel_dfb306e6b8ea4cff970aa2ea3ecf4ceb(v0,v1,v2,v3,v4,v6,v7)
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
    Finch.@finch_kernel function kernel_d2191afc13194f3dbab27626d49a4e5d(v0,v1,v2,v3,v4,v5)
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
    Finch.@finch_kernel function kernel_6129995e891f4d5489d3c568756b06d7(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
    Finch.@finch_kernel function kernel_693fa135b35b4add86d602b7fdb2a435(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
    Finch.@finch_kernel function kernel_26cd2cda247f4d9fb8ce3ba2ad8ae0b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v23)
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
    Finch.@finch_kernel function kernel_a4d0d95e73c4411ea0c8054433f45178(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
    Finch.@finch_kernel function kernel_1c9f2bfd06fd4fcb94fe04ed11faa812(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
    Finch.@finch_kernel function kernel_d05073cc70ec4069ba4379494409bf42(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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
    Finch.@finch_kernel function kernel_c37be58a200f49469408e9d36a8dcb09(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v28)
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
    Finch.@finch_kernel function kernel_46acb37ccecd4eb1bbd22b151cc1008b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
    Finch.@finch_kernel function kernel_dc65a58383364581999694b1f6806a30(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v29)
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
    Finch.@finch_kernel function kernel_e5cb3317554d40c1ad06eac3fe7a42a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
    Finch.@finch_kernel function kernel_d7cb89f3e4364505a3d92763f5d863f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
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
    Finch.@finch_kernel function kernel_993b3dadb10f46b2980065d423de5288(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v30)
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
    Finch.@finch_kernel function kernel_16e8cd74330d472897531c5d2ca6175b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v28)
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
    Finch.@finch_kernel function kernel_acc171e02575437fb6769c3366e51459(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
    Finch.@finch_kernel function kernel_0c58677f77a648b3868eb54291de537c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
    Finch.@finch_kernel function kernel_f657c31b17c8445ab988fa42c7f4ac72(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
    Finch.@finch_kernel function kernel_b139b306c97746b194323ef82cc841ec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
    Finch.@finch_kernel function kernel_53c3931c3ee3477da3931690c4e1c6c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
    Finch.@finch_kernel function kernel_7aa1b97c7744456886c6f1e89dc54efa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# reuses kernel_e5cb3317554d40c1ad06eac3fe7a42a6

# block kernel 23
# arguments: #active#16666 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16717_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16723_stored#16724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16729_stored#16730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16735_stored#16737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16666_alt#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16666_in_dense#16679 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket_prev#16633 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16643 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16647 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16648 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#16717_stored#16718, ##G_T#16723_stored#16724, ##G_T#16729_stored#16730, ##G_T#16735_stored#16737, ##active#16666_alt#16677, ##active#16666_in_dense#16679, #D_bucket_prev#16633, #D_reached#16648, #G_T#16717, #G_stored#16719, #active#16666, #bucket#16643, #delta#16630, #hi#16647, #lo#16646, #start#16631, D, G
# reuses kernel_d7cb89f3e4364505a3d92763f5d863f8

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
    Finch.@finch_kernel function kernel_a87fa013524544848b79a9194ab73b01(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
    Finch.@finch_kernel function kernel_d1dadd921b89472fb420ff5c30905c3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
    Finch.@finch_kernel function kernel_ec5bb615a55844e98aa447959a3b0bee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
    Finch.@finch_kernel function kernel_1eac68d35b05446ca83b6d34637df316(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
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
# reuses kernel_993b3dadb10f46b2980065d423de5288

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
    Finch.@finch_kernel function kernel_b453d9dbccb645afb915c1afcd1193aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
    Finch.@finch_kernel function kernel_b3028f6cdc914dcd809e19c8082e96d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    Finch.@finch_kernel function kernel_69ba2b90f17840b38f3ab1144313239a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
    Finch.@finch_kernel function kernel_ba23b6df71e84985b82efbee2e378dea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
    Finch.@finch_kernel function kernel_15a387fca799499b976eb52ab073b47a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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
    Finch.@finch_kernel function kernel_f57a297189e343caa5993b04304a9797(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
    Finch.@finch_kernel function kernel_43cf1479ff6c431498660aae79801ea3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v23)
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
    Finch.@finch_kernel function kernel_673b23d5d6b344a0b3b18ff28d18b5a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_7d809cdf6bea44d7b3a5c2ce8a6535d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v24,v25)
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
    Finch.@finch_kernel function kernel_8ea3d0a8bbe54833b47818dbe272e12e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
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
    Finch.@finch_kernel function kernel_7a46d3b29d374f17b676ddda094a5263(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    Finch.@finch_kernel function kernel_3198781c826d4b5286227d3496f82172(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_f4142a636708431fb33c32a7c5219575(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    Finch.@finch_kernel function kernel_44772244bb744b76afe6c3aaa92afd48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    Finch.@finch_kernel function kernel_4e823b7639fa42439226400cd653dbc6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    Finch.@finch_kernel function kernel_5c0c25ed72364e83a19126536f43203f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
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
    Finch.@finch_kernel function kernel_61f6cf516ff04b0fb42bd86181764c02(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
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
    Finch.@finch_kernel function kernel_36c0276d7d494ff5bdbe8a40f2d110f5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v25)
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
    Finch.@finch_kernel function kernel_d2cc56904bdd4c82b7b5554cec144c7e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
    Finch.@finch_kernel function kernel_cab4fac1b8f04993944e7ba328e3190e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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
    Finch.@finch_kernel function kernel_6fe46f0be05346adac9c3727056c8f3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v21)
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
    Finch.@finch_kernel function kernel_595ec29da8174470b80339bd37f30eb6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
    Finch.@finch_kernel function kernel_c4d979bcd12d4a48ab96de0ffbdbe881(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
    Finch.@finch_kernel function kernel_32fbe3f3b68740c882a32a21542992e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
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
    Finch.@finch_kernel function kernel_02bf2c769a1945c2abd2ede99268bc30(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v21,v27,v28)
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
    Finch.@finch_kernel function kernel_befbf197f4834e9d90597e7a97ef5b09(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
    Finch.@finch_kernel function kernel_3d407a855b7f43f9812fc7e3ba48abe3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v29,v30)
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
    Finch.@finch_kernel function kernel_c71d77ab0dc642d69aed285fd7e19ab5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v28)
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
    Finch.@finch_kernel function kernel_bbe8cc8f0d034897b08cd97c55607c6c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
    Finch.@finch_kernel function kernel_8e1dda45307644acabe57bfcf73cc41c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
    Finch.@finch_kernel function kernel_69536e9ba36c4ac8ad315c4873569b40(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
    Finch.@finch_kernel function kernel_864a6e4a55c147dfb4afef7dac615d32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
    Finch.@finch_kernel function kernel_66d9dee21b394f3da32c407668913440(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
    Finch.@finch_kernel function kernel_8d4dd2abd3434be5a644bb72e630fcda(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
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
    Finch.@finch_kernel function kernel_cd59bb7905b9434292addfa2c1d7f935(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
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
    Finch.@finch_kernel function kernel_697e256f71194932a1e64bc864f27e21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v30)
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
    Finch.@finch_kernel function kernel_d91f4d7aaab04969bcda273716a383da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
    Finch.@finch_kernel function kernel_d5ed6e4c5f344eae9ba8a363defeb65c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
    Finch.@finch_kernel function kernel_e54d791444ec435b8c24ec7f502b6ff2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v26,v27)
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
    Finch.@finch_kernel function kernel_dca08ee2d51c4ca4b759c77e8eff1980(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25)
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
    Finch.@finch_kernel function kernel_5a950ef395ac463f90d730e2a8e7111d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v22,v29,v30)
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
    Finch.@finch_kernel function kernel_54fadd4eab494012bbd476596cad4a5b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
    Finch.@finch_kernel function kernel_d787ed4a9c8642a29eb95af7cb09f0b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v24,v31,v32)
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
    Finch.@finch_kernel function kernel_6cd1a9ab2598432db9c74aa4adff29c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30)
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
    Finch.@finch_kernel function kernel_4939e54dc4744157bbef7acac3c34ec5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
    Finch.@finch_kernel function kernel_2b0ada7f5a8440e38de379b1bf4b9e4c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
    Finch.@finch_kernel function kernel_2290f9fef6a046f8a1522ef3d4d6cdd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
    Finch.@finch_kernel function kernel_7f318e29feb7465283654035a23c5104(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
    Finch.@finch_kernel function kernel_9b24970728ad46eba8c18b730f563b3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
    Finch.@finch_kernel function kernel_f26fbf8ac4ba46f0ac44b6dd890743db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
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
    Finch.@finch_kernel function kernel_b49046626e6e4608960fc470c8de0871(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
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
    Finch.@finch_kernel function kernel_8db52da5ca8a4022a77e7bbbb530f688(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v32)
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
    Finch.@finch_kernel function kernel_6a9add2229094d9496d11406b4faef3a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
    Finch.@finch_kernel function kernel_08b9fd5a090a479da1bbfdd61a497568(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
    Finch.@finch_kernel function kernel_d1a47801c9a348c190237ac5e86f52c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
    Finch.@finch_kernel function kernel_bcbd963a05c94b23a24e9ebc22fd5f99(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v23)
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
    Finch.@finch_kernel function kernel_b575c5e1b6f546d48b4408541616bf93(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_58f48b0c81c548219cbed893a0b98c75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
    Finch.@finch_kernel function kernel_765b494ebc434849b7f66553b1ecaec6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_ac2d2f6a70ee49a891f61759fca25420(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_bf2ef4aebab74e3f86613d19a342fb3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
    Finch.@finch_kernel function kernel_eddc54663e3b4f888ce93638b4cc884b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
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
    Finch.@finch_kernel function kernel_97534e0fec634ee98de120e6b8dbb5e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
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
    Finch.@finch_kernel function kernel_213688eb4ee147e48bfcb78154fc626c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
    Finch.@finch_kernel function kernel_640670002f764f0d88f084dd3c6f61a8(v0,v1,v2)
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
    Finch.@finch_kernel function kernel_2144af2edd3a4a32bc16e678cee58309(v0,v1,v2)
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
    Finch.@finch_kernel function kernel_bf11fb0b197d4bbb9426de3923aa4157(v0,v1,v2,v3,v4)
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
    Finch.@finch_kernel function kernel_c42b31bc29554a7780ab9eb219fe8a98(v0,v1,v2,v3,v4,v5,v6,v8,v11)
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
    Finch.@finch_kernel function kernel_0d8386fe47bd4d228a74e66fa861a0cf(v0,v1,v2,v3,v4,v5)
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
    Finch.@finch_kernel function kernel_3114d657893c40329904a6a3023a72c0(v0,v1,v2,v3,v4,v5,v6,v7,v10,v12,v13)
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
    Finch.@finch_kernel function kernel_d5e262e11c7d4b729f5463b5cb929e2f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
    Finch.@finch_kernel function kernel_cced8f0860ff4b51ae72bcff7cfee6ce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
    Finch.@finch_kernel function kernel_7a0af54a94b64511a5e530fa4ac1c492(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v21)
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
    Finch.@finch_kernel function kernel_c48e040e08b1453188eb7ca36e2849d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
    Finch.@finch_kernel function kernel_792e8a6e5a3d42c982ca033760e9da04(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
    Finch.@finch_kernel function kernel_f0b934cdd9d3497d9aeabadc75fdc9b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
    Finch.@finch_kernel function kernel_5aea04f9a2984bb3b4a4789f4ef58e91(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
    Finch.@finch_kernel function kernel_45bad5c7b05740019b52df5d42bea1dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
    Finch.@finch_kernel function kernel_1b81849eefc543019136ee72c3976a34(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
    Finch.@finch_kernel function kernel_7b581e73419849528329c7e6438bbca2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
    Finch.@finch_kernel function kernel_189b310cd83d405399763f4a1dc94e59(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
    Finch.@finch_kernel function kernel_2df59a0adfac44a3bc3116001acd706a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
    Finch.@finch_kernel function kernel_9e62bff36fef469b9b3edcf6035f6c61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
    Finch.@finch_kernel function kernel_97440033099a44a885fad24723b60f18(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
    Finch.@finch_kernel function kernel_502f6cb3f0f346b38695ababa2277249(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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
    Finch.@finch_kernel function kernel_92e1f1693cb64c9c8e0d605046151a3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# reuses kernel_640670002f764f0d88f084dd3c6f61a8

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
    local _init_arg_16628, D, _ok_16664, _condition_16665, _delta_16630, _start_16631, _init_arg_16634, _D_bucket_16632, _ok_16642, _condition_16663, _bucket_16643, _remaining_16644, _condition_16651, _init_arg_16672, _active_16666, _G_T_16717, _G_stored_16719, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _lo_16646, _hi_16647, _count_16645, _condition_16650, _D_bucket_prev_16633, _push_pull_cost_16720, _push_pull_cost_16721, _push_pull_condition_16722, _D_reached_16648, _short_circuit_17014, _init_arg_16678, __active_16666_alt_16677, __active_16666_in_dense_16679, _push_pull_cost_16726, _push_pull_cost_16727, _push_pull_condition_16728, _short_circuit_17296, __active_16666_nnz_16682, __active_16666_use_dense_16680, __active_16666_to_sparse_16681, __active_16666_stored_16683, _push_pull_cost_16732, _push_pull_cost_16733, _push_pull_condition_16734, _short_circuit_17882, ___active_16666_alt_16677_stored_16736, _push_pull_cost_16739, _push_pull_cost_16740, _push_pull_condition_16741, _short_circuit_18029, __active_16666_in_alt_16684, _G_L_16636, _G_H_16639, _bucket_16652, _remaining_16653, _condition_16662, _lo_16655, _hi_16656, _count_16654, _condition_16661, _init_arg_16674, _active_16667, _D_reached_16657, _init_arg_16686, __active_16667_alt_16685, __active_16667_in_dense_16687, __active_16667_nnz_16690, __active_16667_use_dense_16688, __active_16667_to_sparse_16689, __active_16667_stored_16691, __active_16667_in_alt_16692, __D_bucket_16632_prev_16668, _init_arg_16675, _active_16669, _D_reached_heavy_16659, _init_arg_16673, _init_arg_16702, __active_16669_alt_16701, __active_16669_in_dense_16703, _init_arg_16694, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16667_nnz_16698, __active_16667_use_dense_16696, __active_16667_to_sparse_16697, __active_16667_stored_16699, __active_16667_in_alt_16700, __active_16669_nnz_16706, __active_16669_use_dense_16704, __active_16669_to_sparse_16705, __active_16669_stored_16707, __active_16669_in_alt_16708, _changed_16769, _D_prev_16670, _init_arg_16676, _active_16671, D_new, _init_arg_16710, __active_16671_alt_16709, __active_16671_in_dense_16711, _changed_16762, _G_T_16742, _G_stored_16744, __G_T_16742_stored_16743, __G_T_16748_stored_16750, _changed_16755, __D_prev_16670_prev_16756, __active_16671_nnz_16714, __active_16671_use_dense_16712, __active_16671_to_sparse_16713, __active_16671_stored_16715, _push_pull_cost_16745, _push_pull_cost_16746, _push_pull_condition_16747, _short_circuit_21164, ___active_16671_alt_16709_stored_16749, _push_pull_cost_16752, _push_pull_cost_16753, _push_pull_condition_16754, _short_circuit_21278, __D_prev_16670_changed_16758, _D_changed_16761, __active_16671_in_alt_16716
    glam_args = (G, source, )
    _init_arg_16628 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_16628, G, source, ) = kernel_c605fab1e333455c9bd5cc36335fa2eb(G, source, _init_arg_16628)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16628[]))), Int(_init_arg_16628[])))
    _init_arg_16628 = glam_release!(_init_arg_16628, glam_args)
    _ok_16664 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_16665 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_16665, D, G, ) = kernel_dfb306e6b8ea4cff970aa2ea3ecf4ceb(D, source, G, _ok_16664, _condition_16665, finch_size(G, 0), finch_size(G, 1))
    _ok_16664 = glam_release!(_ok_16664, glam_args)
    if _condition_16665[]
        _condition_16665 = glam_release!(_condition_16665, glam_args)
        _delta_16630 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_16631 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_16634 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_16630, _init_arg_16634, _start_16631, D, G, ) = kernel_d2191afc13194f3dbab27626d49a4e5d(D, G, _delta_16630, _start_16631, _init_arg_16634, finch_size(D, 0))
        _D_bucket_16632 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16634[]))), Int(_init_arg_16634[])))
        _init_arg_16634 = glam_release!(_init_arg_16634, glam_args)
        _ok_16642 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_16663 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_16632, _condition_16663, _delta_16630, _start_16631, D, G, ) = kernel_6129995e891f4d5489d3c568756b06d7(G, _delta_16630, _D_bucket_16632, _start_16631, D, _ok_16642, _condition_16663, finch_size(G, 0), finch_size(G, 1))
        _ok_16642 = glam_release!(_ok_16642, glam_args)
        if _condition_16663[]
            _condition_16663 = glam_release!(_condition_16663, glam_args)
            _bucket_16643 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_16644 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_16651 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_16672 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_bucket_16643, _condition_16651, _delta_16630, _init_arg_16672, _start_16631, D, G, ) = kernel_693fa135b35b4add86d602b7fdb2a435(_D_bucket_16632, _delta_16630, _start_16631, D, G, _bucket_16643, _remaining_16644, _condition_16651, _init_arg_16672)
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
                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_16632, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _condition_16650, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_26cd2cda247f4d9fb8ce3ba2ad8ae0b4(_start_16631, _bucket_16643, _delta_16630, D, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _G_T_16717, _G_stored_16719, _active_16666, G, _lo_16646, _hi_16647, _D_bucket_16632, _count_16645, _condition_16650, finch_size(D, 0), finch_size(_D_bucket_16632, 0))
                _count_16645 = glam_release!(_count_16645, glam_args)
                while _condition_16650[]
                    _condition_16650 = glam_release!(_condition_16650, glam_args)
                    _D_bucket_prev_16633 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16632, 0), ))
                    _push_pull_cost_16720 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_16721 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_16722 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _push_pull_condition_16722, _start_16631, D, G, ) = kernel_a4d0d95e73c4411ea0c8054433f45178(_D_bucket_16632, _G_T_16717, __G_T_16717_stored_16718, G, _G_stored_16719, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _D_bucket_prev_16633, _push_pull_cost_16720, _push_pull_cost_16721, _push_pull_condition_16722, finch_size(_D_bucket_16632, 0))
                    _push_pull_cost_16720 = glam_release!(_push_pull_cost_16720, glam_args)
                    _push_pull_cost_16721 = glam_release!(_push_pull_cost_16721, glam_args)
                    if _push_pull_condition_16722[]
                        _push_pull_condition_16722 = glam_release!(_push_pull_condition_16722, glam_args)
                        _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_16717, 0), ))
                        _short_circuit_17014 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_1c9f2bfd06fd4fcb94fe04ed11faa812(_D_bucket_16632, _G_T_16717, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_prev_16633, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, _D_reached_16648, _short_circuit_17014, finch_size(_D_bucket_16632, 0), finch_size(_G_T_16717, 0))
                        _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                        _short_circuit_17014 = glam_release!(_short_circuit_17014, glam_args)
                    else
                        _push_pull_condition_16722 = glam_release!(_push_pull_condition_16722, glam_args)
                        _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                        (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_d05073cc70ec4069ba4379494409bf42(_D_bucket_16632, G, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _D_reached_16648, finch_size(_D_bucket_16632, 0), finch_size(G, 1))
                        _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                    end
                    _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_16645 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16650 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_16678 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _condition_16650, _delta_16630, _hi_16647, _init_arg_16678, _lo_16646, _start_16631, D, G, ) = kernel_c37be58a200f49469408e9d36a8dcb09(D, _D_reached_16648, _lo_16646, _hi_16647, _D_bucket_prev_16633, _active_16666, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _G_T_16717, _G_stored_16719, _bucket_16643, _delta_16630, _start_16631, G, _D_bucket_16632, _count_16645, _condition_16650, _init_arg_16678, finch_size(D, 0), finch_size(_D_reached_16648, 0), finch_size(_D_bucket_16632, 0))
                    _D_reached_16648 = glam_release!(_D_reached_16648, glam_args)
                    _count_16645 = glam_release!(_count_16645, glam_args)
                    __active_16666_alt_16677 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16678[]))), Int(_init_arg_16678[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16678[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_16678 = glam_release!(_init_arg_16678, glam_args)
                    __active_16666_in_dense_16679 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _condition_16650, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_46acb37ccecd4eb1bbd22b151cc1008b(__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _condition_16650, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, __active_16666_in_dense_16679)
                    while _condition_16650[]
                        _condition_16650 = glam_release!(_condition_16650, glam_args)
                        _active_16666 = glam_release!(_active_16666, glam_args)
                        _active_16666 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16633, 0), ))
                        _push_pull_cost_16726 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_16727 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_16728 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _push_pull_condition_16728, _start_16631, D, G, ) = kernel_dc65a58383364581999694b1f6806a30(_D_bucket_prev_16633, _D_bucket_16632, _G_T_16717, __G_T_16723_stored_16724, G, _G_stored_16719, __G_T_16717_stored_16718, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _active_16666, _push_pull_cost_16726, _push_pull_cost_16727, _push_pull_condition_16728, finch_size(_D_bucket_prev_16633, 0), finch_size(_active_16666, 0))
                        _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                        _push_pull_cost_16726 = glam_release!(_push_pull_cost_16726, glam_args)
                        _push_pull_cost_16727 = glam_release!(_push_pull_cost_16727, glam_args)
                        if _push_pull_condition_16728[]
                            _push_pull_condition_16728 = glam_release!(_push_pull_condition_16728, glam_args)
                            _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_16717, 0), ))
                            _short_circuit_17296 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_e5cb3317554d40c1ad06eac3fe7a42a6(_active_16666, _G_T_16717, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_stored_16719, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, _D_reached_16648, _short_circuit_17296, finch_size(_active_16666, 0), finch_size(_G_T_16717, 0))
                            _short_circuit_17296 = glam_release!(_short_circuit_17296, glam_args)
                        else
                            _push_pull_condition_16728 = glam_release!(_push_pull_condition_16728, glam_args)
                            _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_d7cb89f3e4364505a3d92763f5d863f8(_active_16666, G, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _D_reached_16648, finch_size(_active_16666, 0), finch_size(G, 1))
                        end
                        _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _count_16645 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16650 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _condition_16650, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_993b3dadb10f46b2980065d423de5288(D, _D_reached_16648, _lo_16646, _hi_16647, _D_bucket_prev_16633, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _start_16631, G, _D_bucket_16632, _count_16645, _condition_16650, finch_size(D, 0), finch_size(_D_reached_16648, 0), finch_size(_D_bucket_16632, 0))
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
                                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_to_sparse_16681, __active_16666_use_dense_16680, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_16e8cd74330d472897531c5d2ca6175b(_D_bucket_prev_16633, _D_bucket_16632, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, _G_T_16717, _G_stored_16719, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, _active_16666, __active_16666_nnz_16682, __active_16666_use_dense_16680, __active_16666_to_sparse_16681, finch_size(_D_bucket_prev_16633, 0), finch_size(_active_16666, 0))
                                __active_16666_nnz_16682 = glam_release!(__active_16666_nnz_16682, glam_args)
                                if __active_16666_to_sparse_16681[]
                                    __active_16666_to_sparse_16681 = glam_release!(__active_16666_to_sparse_16681, glam_args)
                                    __active_16666_alt_16677 = glam_release!(__active_16666_alt_16677, glam_args)
                                    __active_16666_alt_16677 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16666, 0), ))
                                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_use_dense_16680, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_acc171e02575437fb6769c3366e51459(_active_16666, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_use_dense_16680, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, __active_16666_alt_16677, finch_size(_active_16666, 0))
                                else
                                    __active_16666_to_sparse_16681 = glam_release!(__active_16666_to_sparse_16681, glam_args)
                                end
                            else
                                __active_16666_in_dense_16679 = glam_release!(__active_16666_in_dense_16679, glam_args)
                                __active_16666_alt_16677 = glam_release!(__active_16666_alt_16677, glam_args)
                                __active_16666_alt_16677 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16633, 0), ))
                                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_0c58677f77a648b3868eb54291de537c(_D_bucket_prev_16633, _D_bucket_16632, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, __active_16666_alt_16677, finch_size(_D_bucket_prev_16633, 0))
                                __active_16666_stored_16683 = glam_dimension_size(__active_16666_alt_16677, 0)
                                __active_16666_use_dense_16680 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_use_dense_16680, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_f657c31b17c8445ab988fa42c7f4ac72(__active_16666_stored_16683, __active_16666_alt_16677, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, __active_16666_use_dense_16680)
                                __active_16666_stored_16683 = glam_release!(__active_16666_stored_16683, glam_args)
                                if __active_16666_use_dense_16680[]
                                    _active_16666 = glam_release!(_active_16666, glam_args)
                                    _active_16666 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16666_alt_16677, 0), ))
                                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_use_dense_16680, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_b139b306c97746b194323ef82cc841ec(__active_16666_alt_16677, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_use_dense_16680, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, _active_16666, finch_size(__active_16666_alt_16677, 0))
                                end
                            end
                            __active_16666_in_dense_16679 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, __active_16666_use_dense_16680, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_53c3931c3ee3477da3931690c4e1c6c8(__active_16666_use_dense_16680, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, __active_16666_in_dense_16679)
                            if __active_16666_use_dense_16680[]
                                __active_16666_use_dense_16680 = glam_release!(__active_16666_use_dense_16680, glam_args)
                                _push_pull_cost_16732 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_cost_16733 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_condition_16734 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _push_pull_condition_16734, _start_16631, D, G, ) = kernel_7aa1b97c7744456886c6f1e89dc54efa(_active_16666, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, __G_T_16729_stored_16730, G, _G_stored_16719, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _push_pull_cost_16732, _push_pull_cost_16733, _push_pull_condition_16734, finch_size(_active_16666, 0))
                                _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                                _push_pull_cost_16732 = glam_release!(_push_pull_cost_16732, glam_args)
                                _push_pull_cost_16733 = glam_release!(_push_pull_cost_16733, glam_args)
                                if _push_pull_condition_16734[]
                                    _push_pull_condition_16734 = glam_release!(_push_pull_condition_16734, glam_args)
                                    _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_16717, 0), ))
                                    _short_circuit_17882 = Finch.ShortCircuitScalar{Inf, Float64}()
                                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_e5cb3317554d40c1ad06eac3fe7a42a6(_active_16666, _G_T_16717, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_stored_16719, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, _D_reached_16648, _short_circuit_17882, finch_size(_active_16666, 0), finch_size(_G_T_16717, 0))
                                    _short_circuit_17882 = glam_release!(_short_circuit_17882, glam_args)
                                else
                                    _push_pull_condition_16734 = glam_release!(_push_pull_condition_16734, glam_args)
                                    _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_d7cb89f3e4364505a3d92763f5d863f8(_active_16666, G, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _D_reached_16648, finch_size(_active_16666, 0), finch_size(G, 1))
                                end
                            else
                                __active_16666_use_dense_16680 = glam_release!(__active_16666_use_dense_16680, glam_args)
                                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_a87fa013524544848b79a9194ab73b01(__active_16666_alt_16677, _D_bucket_16632, _D_bucket_prev_16633, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_in_dense_16679, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, finch_size(__active_16666_alt_16677, 0))
                                _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                                ___active_16666_alt_16677_stored_16736 = glam_dimension_size(__active_16666_alt_16677, 0)
                                _push_pull_cost_16739 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_cost_16740 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                                _push_pull_condition_16741 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _push_pull_condition_16741, _start_16631, D, G, ) = kernel_d1dadd921b89472fb420ff5c30905c3f(_G_T_16717, ___active_16666_alt_16677_stored_16736, __G_T_16735_stored_16737, G, _G_stored_16719, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _push_pull_cost_16739, _push_pull_cost_16740, _push_pull_condition_16741)
                                ___active_16666_alt_16677_stored_16736 = glam_release!(___active_16666_alt_16677_stored_16736, glam_args)
                                _push_pull_cost_16739 = glam_release!(_push_pull_cost_16739, glam_args)
                                _push_pull_cost_16740 = glam_release!(_push_pull_cost_16740, glam_args)
                                if _push_pull_condition_16741[]
                                    _push_pull_condition_16741 = glam_release!(_push_pull_condition_16741, glam_args)
                                    _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_16717, 0), ))
                                    _short_circuit_18029 = Finch.ShortCircuitScalar{Inf, Float64}()
                                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_ec5bb615a55844e98aa447959a3b0bee(__active_16666_alt_16677, _G_T_16717, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, _D_reached_16648, _short_circuit_18029, finch_size(__active_16666_alt_16677, 0), finch_size(_G_T_16717, 0))
                                    _short_circuit_18029 = glam_release!(_short_circuit_18029, glam_args)
                                else
                                    _push_pull_condition_16741 = glam_release!(_push_pull_condition_16741, glam_args)
                                    _D_reached_16648 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_prev_16633, _D_reached_16648, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_1eac68d35b05446ca83b6d34637df316(__active_16666_alt_16677, G, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_in_dense_16679, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, _D_reached_16648, finch_size(__active_16666_alt_16677, 0), finch_size(G, 1))
                                end
                            end
                            _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_16645 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16650 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _D_bucket_16632, _D_bucket_prev_16633, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _condition_16650, _delta_16630, _hi_16647, _lo_16646, _start_16631, D, G, ) = kernel_993b3dadb10f46b2980065d423de5288(D, _D_reached_16648, _lo_16646, _hi_16647, _D_bucket_prev_16633, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_dense_16679, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _start_16631, G, _D_bucket_16632, _count_16645, _condition_16650, finch_size(D, 0), finch_size(_D_reached_16648, 0), finch_size(_D_bucket_16632, 0))
                            _D_reached_16648 = glam_release!(_D_reached_16648, glam_args)
                            _count_16645 = glam_release!(_count_16645, glam_args)
                        end
                        _condition_16650 = glam_release!(_condition_16650, glam_args)
                        break
                    end
                    _condition_16650 = glam_release!(_condition_16650, glam_args)
                    __active_16666_in_alt_16684 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, __active_16666_in_alt_16684, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _start_16631, D, G, ) = kernel_b453d9dbccb645afb915c1afcd1193aa(__active_16666_in_dense_16679, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, __active_16666_alt_16677, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _start_16631, D, G, __active_16666_in_alt_16684)
                    __active_16666_in_dense_16679 = glam_release!(__active_16666_in_dense_16679, glam_args)
                    _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                    _D_bucket_prev_16633 = glam_release!(_D_bucket_prev_16633, glam_args)
                    _hi_16647 = glam_release!(_hi_16647, glam_args)
                    _lo_16646 = glam_release!(_lo_16646, glam_args)
                    if __active_16666_in_alt_16684[]
                        __active_16666_in_alt_16684 = glam_release!(__active_16666_in_alt_16684, glam_args)
                        _active_16666 = glam_release!(_active_16666, glam_args)
                        _active_16666 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16666_alt_16677, 0), ))
                        (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _delta_16630, _start_16631, D, G, ) = kernel_b3028f6cdc914dcd809e19c8082e96d5(__active_16666_alt_16677, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _G_T_16717, _G_stored_16719, _bucket_16643, _delta_16630, _start_16631, D, G, _active_16666, finch_size(__active_16666_alt_16677, 0))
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
                (__G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _G_T_16717, _G_stored_16719, _active_16666, _bucket_16643, _condition_16651, _delta_16630, _start_16631, D, G, ) = kernel_69ba2b90f17840b38f3ab1144313239a(_bucket_16643, D, _start_16631, _delta_16630, __G_T_16717_stored_16718, __G_T_16723_stored_16724, __G_T_16729_stored_16730, __G_T_16735_stored_16737, _G_T_16717, _G_stored_16719, _active_16666, G, _remaining_16644, _condition_16651, finch_size(D, 0))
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
            (_G_H_16639, _G_L_16636, _bucket_16652, _condition_16662, _delta_16630, _start_16631, D, ) = kernel_ba23b6df71e84985b82efbee2e378dea(_delta_16630, G, _start_16631, D, _G_L_16636, _G_H_16639, _bucket_16652, _remaining_16653, _condition_16662, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
            _remaining_16653 = glam_release!(_remaining_16653, glam_args)
            while _condition_16662[]
                _condition_16662 = glam_release!(_condition_16662, glam_args)
                _lo_16655 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16656 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_16632, _G_H_16639, _G_L_16636, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_15a387fca799499b976eb52ab073b47a(_start_16631, _bucket_16652, _delta_16630, D, _G_H_16639, _G_L_16636, _lo_16655, _hi_16656, _D_bucket_16632, _count_16654, _condition_16661, finch_size(D, 0), finch_size(_D_bucket_16632, 0))
                _count_16654 = glam_release!(_count_16654, glam_args)
                while _condition_16661[]
                    _condition_16661 = glam_release!(_condition_16661, glam_args)
                    _D_bucket_prev_16633 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16632, 0), ))
                    _init_arg_16674 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _init_arg_16674, _lo_16655, _start_16631, D, ) = kernel_f57a297189e343caa5993b04304a9797(_D_bucket_16632, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _D_bucket_prev_16633, _init_arg_16674, finch_size(_D_bucket_16632, 0))
                    _active_16667 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16674[]))), Int(_init_arg_16674[])))
                    _init_arg_16674 = glam_release!(_init_arg_16674, glam_args)
                    _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16632, 0), ))
                    _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_16686 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _init_arg_16686, _lo_16655, _start_16631, D, ) = kernel_43cf1479ff6c431498660aae79801ea3(_D_bucket_16632, _G_L_16636, D, _lo_16655, _hi_16656, _D_bucket_prev_16633, _active_16667, _G_H_16639, _bucket_16652, _delta_16630, _start_16631, _D_reached_16657, _count_16654, _condition_16661, _init_arg_16686, finch_size(_D_bucket_16632, 0), finch_size(_G_L_16636, 1), finch_size(D, 0), finch_size(_D_reached_16657, 0))
                    _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                    _active_16667 = glam_release!(_active_16667, glam_args)
                    _count_16654 = glam_release!(_count_16654, glam_args)
                    __active_16667_alt_16685 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16686[]))), Int(_init_arg_16686[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16686[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_16686 = glam_release!(_init_arg_16686, glam_args)
                    __active_16667_in_dense_16687 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16667_alt_16685, __active_16667_in_dense_16687, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_673b23d5d6b344a0b3b18ff28d18b5a1(__active_16667_alt_16685, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_dense_16687)
                    while _condition_16661[]
                        _condition_16661 = glam_release!(_condition_16661, glam_args)
                        _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16633, 0), ))
                        _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16633, 0), ))
                        _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_16667_alt_16685, __active_16667_in_dense_16687, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_7d809cdf6bea44d7b3a5c2ce8a6535d4(_D_bucket_prev_16633, _D_bucket_16632, _G_L_16636, D, _lo_16655, _hi_16656, __active_16667_alt_16685, __active_16667_in_dense_16687, _G_H_16639, _bucket_16652, _delta_16630, _start_16631, _active_16667, _D_reached_16657, _count_16654, _condition_16661, finch_size(_D_bucket_prev_16633, 0), finch_size(_D_bucket_16632, 0), finch_size(_G_L_16636, 1), finch_size(D, 0), finch_size(_active_16667, 0), finch_size(_D_reached_16657, 0))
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
                                (__active_16667_alt_16685, __active_16667_to_sparse_16689, __active_16667_use_dense_16688, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_8ea3d0a8bbe54833b47818dbe272e12e(_D_bucket_prev_16633, _D_bucket_16632, __active_16667_alt_16685, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, __active_16667_nnz_16690, __active_16667_use_dense_16688, __active_16667_to_sparse_16689, finch_size(_D_bucket_prev_16633, 0), finch_size(_active_16667, 0))
                                __active_16667_nnz_16690 = glam_release!(__active_16667_nnz_16690, glam_args)
                                if __active_16667_to_sparse_16689[]
                                    __active_16667_to_sparse_16689 = glam_release!(__active_16667_to_sparse_16689, glam_args)
                                    __active_16667_alt_16685 = glam_release!(__active_16667_alt_16685, glam_args)
                                    __active_16667_alt_16685 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16667, 0), ))
                                    (__active_16667_alt_16685, __active_16667_use_dense_16688, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_7a46d3b29d374f17b676ddda094a5263(_active_16667, __active_16667_use_dense_16688, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_alt_16685, finch_size(_active_16667, 0))
                                else
                                    __active_16667_to_sparse_16689 = glam_release!(__active_16667_to_sparse_16689, glam_args)
                                end
                            else
                                __active_16667_in_dense_16687 = glam_release!(__active_16667_in_dense_16687, glam_args)
                                __active_16667_alt_16685 = glam_release!(__active_16667_alt_16685, glam_args)
                                __active_16667_alt_16685 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16633, 0), ))
                                (__active_16667_alt_16685, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_3198781c826d4b5286227d3496f82172(_D_bucket_prev_16633, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_alt_16685, finch_size(_D_bucket_prev_16633, 0))
                                __active_16667_stored_16691 = glam_dimension_size(__active_16667_alt_16685, 0)
                                __active_16667_use_dense_16688 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16667_alt_16685, __active_16667_use_dense_16688, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_f4142a636708431fb33c32a7c5219575(__active_16667_stored_16691, __active_16667_alt_16685, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_use_dense_16688)
                                __active_16667_stored_16691 = glam_release!(__active_16667_stored_16691, glam_args)
                                if __active_16667_use_dense_16688[]
                                    _active_16667 = glam_release!(_active_16667, glam_args)
                                    _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16667_alt_16685, 0), ))
                                    (__active_16667_alt_16685, __active_16667_use_dense_16688, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_44772244bb744b76afe6c3aaa92afd48(__active_16667_alt_16685, __active_16667_use_dense_16688, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, finch_size(__active_16667_alt_16685, 0))
                                end
                            end
                            __active_16667_in_dense_16687 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16667_alt_16685, __active_16667_in_dense_16687, __active_16667_use_dense_16688, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_4e823b7639fa42439226400cd653dbc6(__active_16667_use_dense_16688, __active_16667_alt_16685, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_dense_16687)
                            if __active_16667_use_dense_16688[]
                                __active_16667_use_dense_16688 = glam_release!(__active_16667_use_dense_16688, glam_args)
                                _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16636, 1), ))
                                (__active_16667_alt_16685, __active_16667_in_dense_16687, _D_bucket_prev_16633, _D_reached_16657, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_5c0c25ed72364e83a19126536f43203f(_active_16667, _D_bucket_16632, _D_bucket_prev_16633, _G_L_16636, __active_16667_alt_16685, __active_16667_in_dense_16687, _G_H_16639, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _D_reached_16657, finch_size(_active_16667, 0), finch_size(_G_L_16636, 1))
                                _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                            else
                                __active_16667_use_dense_16688 = glam_release!(__active_16667_use_dense_16688, glam_args)
                                _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16636, 1), ))
                                (__active_16667_alt_16685, __active_16667_in_dense_16687, _D_bucket_prev_16633, _D_reached_16657, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_61f6cf516ff04b0fb42bd86181764c02(__active_16667_alt_16685, _D_bucket_16632, _D_bucket_prev_16633, _G_L_16636, __active_16667_in_dense_16687, _G_H_16639, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _D_reached_16657, finch_size(__active_16667_alt_16685, 0), finch_size(_G_L_16636, 1))
                                _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                            end
                            _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16667_alt_16685, __active_16667_in_dense_16687, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_36c0276d7d494ff5bdbe8a40f2d110f5(D, _D_reached_16657, _lo_16655, _hi_16656, _D_bucket_prev_16633, __active_16667_alt_16685, __active_16667_in_dense_16687, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _start_16631, _D_bucket_16632, _count_16654, _condition_16661, finch_size(D, 0), finch_size(_D_reached_16657, 0), finch_size(_D_bucket_16632, 0))
                            _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                            _count_16654 = glam_release!(_count_16654, glam_args)
                        end
                        _condition_16661 = glam_release!(_condition_16661, glam_args)
                        break
                    end
                    _condition_16661 = glam_release!(_condition_16661, glam_args)
                    __active_16667_in_alt_16692 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16667_in_alt_16692, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_d2cc56904bdd4c82b7b5554cec144c7e(__active_16667_in_dense_16687, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_alt_16692)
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
                (__D_bucket_16632_prev_16668, _D_bucket_16632, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _init_arg_16675, _start_16631, D, ) = kernel_cab4fac1b8f04993944e7ba328e3190e(D, _lo_16655, _hi_16656, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _start_16631, _D_bucket_16632, __D_bucket_16632_prev_16668, _init_arg_16675, finch_size(D, 0), finch_size(_D_bucket_16632, 0))
                _hi_16656 = glam_release!(_hi_16656, glam_args)
                _lo_16655 = glam_release!(_lo_16655, glam_args)
                _active_16669 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16675[]))), Int(_init_arg_16675[])))
                _init_arg_16675 = glam_release!(_init_arg_16675, glam_args)
                _D_reached_heavy_16659 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_16639, 1), ))
                _remaining_16653 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16662 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_16673 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_16632_prev_16668, _G_H_16639, _G_L_16636, _active_16669, _bucket_16652, _condition_16662, _delta_16630, _init_arg_16673, _start_16631, D, ) = kernel_6fe46f0be05346adac9c3727056c8f3d(_D_bucket_16632, _G_H_16639, D, _bucket_16652, _start_16631, _delta_16630, __D_bucket_16632_prev_16668, _G_L_16636, _active_16669, _D_reached_heavy_16659, _remaining_16653, _condition_16662, _init_arg_16673, finch_size(_D_bucket_16632, 0), finch_size(_G_H_16639, 1), finch_size(D, 0), finch_size(_D_reached_heavy_16659, 0))
                _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                _D_reached_heavy_16659 = glam_release!(_D_reached_heavy_16659, glam_args)
                _remaining_16653 = glam_release!(_remaining_16653, glam_args)
                _active_16667 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16673[]))), Int(_init_arg_16673[])))
                _init_arg_16673 = glam_release!(_init_arg_16673, glam_args)
                _init_arg_16702 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_16632_prev_16668, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16662, _delta_16630, _init_arg_16702, _start_16631, D, ) = kernel_595ec29da8174470b80339bd37f30eb6(_active_16669, __D_bucket_16632_prev_16668, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16662, _delta_16630, _start_16631, D, _init_arg_16702)
                _active_16669 = glam_release!(_active_16669, glam_args)
                __active_16669_alt_16701 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16702[]))), Int(_init_arg_16702[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16702[])), Finch.PlusOneVector(Int64[])))
                _init_arg_16702 = glam_release!(_init_arg_16702, glam_args)
                __active_16669_in_dense_16703 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16662, _delta_16630, _start_16631, D, ) = kernel_c4d979bcd12d4a48ab96de0ffbdbe881(__D_bucket_16632_prev_16668, __active_16669_alt_16701, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16662, _delta_16630, _start_16631, D, __active_16669_in_dense_16703)
                while _condition_16662[]
                    _condition_16662 = glam_release!(_condition_16662, glam_args)
                    _lo_16655 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_16656 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_32fbe3f3b68740c882a32a21542992e5(_start_16631, _bucket_16652, _delta_16630, D, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _lo_16655, _hi_16656, _D_bucket_16632, _count_16654, _condition_16661, finch_size(D, 0), finch_size(_D_bucket_16632, 0))
                    _count_16654 = glam_release!(_count_16654, glam_args)
                    while _condition_16661[]
                        _condition_16661 = glam_release!(_condition_16661, glam_args)
                        _D_bucket_prev_16633 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16632, 0), ))
                        _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16632, 0), ))
                        _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_16694 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _D_bucket_prev_16633, _D_bucket_16632 = _D_bucket_16632, _D_bucket_prev_16633
                        (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _init_arg_16694, _lo_16655, _start_16631, D, ) = kernel_02bf2c769a1945c2abd2ede99268bc30(_D_bucket_16632, _G_L_16636, D, _lo_16655, _hi_16656, _active_16667, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _bucket_16652, _delta_16630, _start_16631, _D_bucket_prev_16633, _D_reached_16657, _count_16654, _condition_16661, _init_arg_16694, finch_size(_D_bucket_16632, 0), finch_size(_G_L_16636, 1), finch_size(D, 0), finch_size(_D_bucket_prev_16633, 0), finch_size(_D_reached_16657, 0))
                        _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                        _count_16654 = glam_release!(_count_16654, glam_args)
                        __active_16667_alt_16693 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16694[]))), Int(_init_arg_16694[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16694[])), Finch.PlusOneVector(Int64[])))
                        _init_arg_16694 = glam_release!(_init_arg_16694, glam_args)
                        __active_16667_in_dense_16695 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_befbf197f4834e9d90597e7a97ef5b09(__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_dense_16695)
                        while _condition_16661[]
                            _condition_16661 = glam_release!(_condition_16661, glam_args)
                            _active_16667 = glam_release!(_active_16667, glam_args)
                            _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16633, 0), ))
                            _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16633, 0), ))
                            _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_3d407a855b7f43f9812fc7e3ba48abe3(_D_bucket_prev_16633, _D_bucket_16632, _G_L_16636, D, _lo_16655, _hi_16656, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _bucket_16652, _delta_16630, _start_16631, _active_16667, _D_reached_16657, _count_16654, _condition_16661, finch_size(_D_bucket_prev_16633, 0), finch_size(_D_bucket_16632, 0), finch_size(_G_L_16636, 1), finch_size(D, 0), finch_size(_active_16667, 0), finch_size(_D_reached_16657, 0))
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
                                    (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_to_sparse_16697, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_c71d77ab0dc642d69aed285fd7e19ab5(_D_bucket_prev_16633, _D_bucket_16632, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, __active_16667_nnz_16698, __active_16667_use_dense_16696, __active_16667_to_sparse_16697, finch_size(_D_bucket_prev_16633, 0), finch_size(_active_16667, 0))
                                    __active_16667_nnz_16698 = glam_release!(__active_16667_nnz_16698, glam_args)
                                    if __active_16667_to_sparse_16697[]
                                        __active_16667_to_sparse_16697 = glam_release!(__active_16667_to_sparse_16697, glam_args)
                                        __active_16667_alt_16693 = glam_release!(__active_16667_alt_16693, glam_args)
                                        __active_16667_alt_16693 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16667, 0), ))
                                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_bbe8cc8f0d034897b08cd97c55607c6c(_active_16667, __D_bucket_16632_prev_16668, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_alt_16693, finch_size(_active_16667, 0))
                                    else
                                        __active_16667_to_sparse_16697 = glam_release!(__active_16667_to_sparse_16697, glam_args)
                                    end
                                else
                                    __active_16667_in_dense_16695 = glam_release!(__active_16667_in_dense_16695, glam_args)
                                    __active_16667_alt_16693 = glam_release!(__active_16667_alt_16693, glam_args)
                                    __active_16667_alt_16693 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16633, 0), ))
                                    (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_8e1dda45307644acabe57bfcf73cc41c(_D_bucket_prev_16633, _D_bucket_16632, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_alt_16693, finch_size(_D_bucket_prev_16633, 0))
                                    __active_16667_stored_16699 = glam_dimension_size(__active_16667_alt_16693, 0)
                                    __active_16667_use_dense_16696 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_69536e9ba36c4ac8ad315c4873569b40(__active_16667_stored_16699, __active_16667_alt_16693, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_use_dense_16696)
                                    __active_16667_stored_16699 = glam_release!(__active_16667_stored_16699, glam_args)
                                    if __active_16667_use_dense_16696[]
                                        _active_16667 = glam_release!(_active_16667, glam_args)
                                        _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16667_alt_16693, 0), ))
                                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_864a6e4a55c147dfb4afef7dac615d32(__active_16667_alt_16693, __D_bucket_16632_prev_16668, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, finch_size(__active_16667_alt_16693, 0))
                                    end
                                end
                                __active_16667_in_dense_16695 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_66d9dee21b394f3da32c407668913440(__active_16667_use_dense_16696, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_dense_16695)
                                if __active_16667_use_dense_16696[]
                                    __active_16667_use_dense_16696 = glam_release!(__active_16667_use_dense_16696, glam_args)
                                    _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16636, 1), ))
                                    (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_prev_16633, _D_reached_16657, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_8d4dd2abd3434be5a644bb72e630fcda(_active_16667, _D_bucket_16632, _D_bucket_prev_16633, _G_L_16636, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _D_reached_16657, finch_size(_active_16667, 0), finch_size(_G_L_16636, 1))
                                    _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                                else
                                    __active_16667_use_dense_16696 = glam_release!(__active_16667_use_dense_16696, glam_args)
                                    _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16636, 1), ))
                                    (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_prev_16633, _D_reached_16657, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_cd59bb7905b9434292addfa2c1d7f935(__active_16667_alt_16693, _D_bucket_16632, _D_bucket_prev_16633, _G_L_16636, __D_bucket_16632_prev_16668, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _D_reached_16657, finch_size(__active_16667_alt_16693, 0), finch_size(_G_L_16636, 1))
                                    _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                                end
                                _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_697e256f71194932a1e64bc864f27e21(D, _D_reached_16657, _lo_16655, _hi_16656, _D_bucket_prev_16633, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _start_16631, _D_bucket_16632, _count_16654, _condition_16661, finch_size(D, 0), finch_size(_D_reached_16657, 0), finch_size(_D_bucket_16632, 0))
                                _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                                _count_16654 = glam_release!(_count_16654, glam_args)
                            end
                            _condition_16661 = glam_release!(_condition_16661, glam_args)
                            break
                        end
                        _condition_16661 = glam_release!(_condition_16661, glam_args)
                        __active_16667_in_alt_16700 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_alt_16700, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_d91f4d7aaab04969bcda273716a383da(__active_16667_in_dense_16695, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_alt_16700)
                        __active_16667_in_dense_16695 = glam_release!(__active_16667_in_dense_16695, glam_args)
                        _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                        _D_bucket_prev_16633 = glam_release!(_D_bucket_prev_16633, glam_args)
                        if __active_16667_in_alt_16700[]
                            __active_16667_in_alt_16700 = glam_release!(__active_16667_in_alt_16700, glam_args)
                            _active_16667 = glam_release!(_active_16667, glam_args)
                            _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16667_alt_16693, 0), ))
                            (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_d5ed6e4c5f344eae9ba8a363defeb65c(__active_16667_alt_16693, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, finch_size(__active_16667_alt_16693, 0))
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
                    (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16662, _delta_16630, _start_16631, D, ) = kernel_e54d791444ec435b8c24ec7f502b6ff2(D, _lo_16655, _hi_16656, __D_bucket_16632_prev_16668, _G_H_16639, _bucket_16652, _start_16631, _delta_16630, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_L_16636, _active_16667, _D_bucket_16632, _active_16669, _D_reached_heavy_16659, _remaining_16653, _condition_16662, finch_size(D, 0), finch_size(__D_bucket_16632_prev_16668, 0), finch_size(_G_H_16639, 1), finch_size(_active_16669, 0), finch_size(_D_reached_heavy_16659, 0))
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
                        (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_dca08ee2d51c4ca4b759c77e8eff1980(_start_16631, _bucket_16652, _delta_16630, D, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _lo_16655, _hi_16656, _D_bucket_16632, _count_16654, _condition_16661, finch_size(D, 0), finch_size(_D_bucket_16632, 0))
                        _count_16654 = glam_release!(_count_16654, glam_args)
                        while _condition_16661[]
                            _condition_16661 = glam_release!(_condition_16661, glam_args)
                            _D_bucket_prev_16633 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16632, 0), ))
                            _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16632, 0), ))
                            _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_16694 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _D_bucket_prev_16633, _D_bucket_16632 = _D_bucket_16632, _D_bucket_prev_16633
                            (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _init_arg_16694, _lo_16655, _start_16631, D, ) = kernel_5a950ef395ac463f90d730e2a8e7111d(_D_bucket_16632, _G_L_16636, D, _lo_16655, _hi_16656, _active_16667, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _active_16669, _bucket_16652, _delta_16630, _start_16631, _D_bucket_prev_16633, _D_reached_16657, _count_16654, _condition_16661, _init_arg_16694, finch_size(_D_bucket_16632, 0), finch_size(_G_L_16636, 1), finch_size(D, 0), finch_size(_D_bucket_prev_16633, 0), finch_size(_D_reached_16657, 0))
                            _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                            _count_16654 = glam_release!(_count_16654, glam_args)
                            __active_16667_alt_16693 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16694[]))), Int(_init_arg_16694[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16694[])), Finch.PlusOneVector(Int64[])))
                            _init_arg_16694 = glam_release!(_init_arg_16694, glam_args)
                            __active_16667_in_dense_16695 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_54fadd4eab494012bbd476596cad4a5b(__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_dense_16695)
                            while _condition_16661[]
                                _condition_16661 = glam_release!(_condition_16661, glam_args)
                                _active_16667 = glam_release!(_active_16667, glam_args)
                                _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16633, 0), ))
                                _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16633, 0), ))
                                _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_d787ed4a9c8642a29eb95af7cb09f0b1(_D_bucket_prev_16633, _D_bucket_16632, _G_L_16636, D, _lo_16655, _hi_16656, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _active_16669, _bucket_16652, _delta_16630, _start_16631, _active_16667, _D_reached_16657, _count_16654, _condition_16661, finch_size(_D_bucket_prev_16633, 0), finch_size(_D_bucket_16632, 0), finch_size(_G_L_16636, 1), finch_size(D, 0), finch_size(_active_16667, 0), finch_size(_D_reached_16657, 0))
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
                                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_to_sparse_16697, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_6cd1a9ab2598432db9c74aa4adff29c2(_D_bucket_prev_16633, _D_bucket_16632, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, __active_16667_nnz_16698, __active_16667_use_dense_16696, __active_16667_to_sparse_16697, finch_size(_D_bucket_prev_16633, 0), finch_size(_active_16667, 0))
                                        __active_16667_nnz_16698 = glam_release!(__active_16667_nnz_16698, glam_args)
                                        if __active_16667_to_sparse_16697[]
                                            __active_16667_to_sparse_16697 = glam_release!(__active_16667_to_sparse_16697, glam_args)
                                            __active_16667_alt_16693 = glam_release!(__active_16667_alt_16693, glam_args)
                                            __active_16667_alt_16693 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16667, 0), ))
                                            (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_4939e54dc4744157bbef7acac3c34ec5(_active_16667, __D_bucket_16632_prev_16668, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_alt_16693, finch_size(_active_16667, 0))
                                        else
                                            __active_16667_to_sparse_16697 = glam_release!(__active_16667_to_sparse_16697, glam_args)
                                        end
                                    else
                                        __active_16667_in_dense_16695 = glam_release!(__active_16667_in_dense_16695, glam_args)
                                        __active_16667_alt_16693 = glam_release!(__active_16667_alt_16693, glam_args)
                                        __active_16667_alt_16693 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16633, 0), ))
                                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_2b0ada7f5a8440e38de379b1bf4b9e4c(_D_bucket_prev_16633, _D_bucket_16632, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_alt_16693, finch_size(_D_bucket_prev_16633, 0))
                                        __active_16667_stored_16699 = glam_dimension_size(__active_16667_alt_16693, 0)
                                        __active_16667_use_dense_16696 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_2290f9fef6a046f8a1522ef3d4d6cdd6(__active_16667_stored_16699, __active_16667_alt_16693, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_use_dense_16696)
                                        __active_16667_stored_16699 = glam_release!(__active_16667_stored_16699, glam_args)
                                        if __active_16667_use_dense_16696[]
                                            _active_16667 = glam_release!(_active_16667, glam_args)
                                            _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16667_alt_16693, 0), ))
                                            (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_7f318e29feb7465283654035a23c5104(__active_16667_alt_16693, __D_bucket_16632_prev_16668, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, finch_size(__active_16667_alt_16693, 0))
                                        end
                                    end
                                    __active_16667_in_dense_16695 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16667_use_dense_16696, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_9b24970728ad46eba8c18b730f563b3d(__active_16667_use_dense_16696, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_dense_16695)
                                    if __active_16667_use_dense_16696[]
                                        __active_16667_use_dense_16696 = glam_release!(__active_16667_use_dense_16696, glam_args)
                                        _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16636, 1), ))
                                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_prev_16633, _D_reached_16657, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_f26fbf8ac4ba46f0ac44b6dd890743db(_active_16667, _D_bucket_16632, _D_bucket_prev_16633, _G_L_16636, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _D_reached_16657, finch_size(_active_16667, 0), finch_size(_G_L_16636, 1))
                                        _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                                    else
                                        __active_16667_use_dense_16696 = glam_release!(__active_16667_use_dense_16696, glam_args)
                                        _D_reached_16657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16636, 1), ))
                                        (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_prev_16633, _D_reached_16657, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_b49046626e6e4608960fc470c8de0871(__active_16667_alt_16693, _D_bucket_16632, _D_bucket_prev_16633, _G_L_16636, __D_bucket_16632_prev_16668, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _D_reached_16657, finch_size(__active_16667_alt_16693, 0), finch_size(_G_L_16636, 1))
                                        _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                                    end
                                    _D_bucket_16632 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                    _count_16654 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _D_bucket_prev_16633, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16661, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_8db52da5ca8a4022a77e7bbbb530f688(D, _D_reached_16657, _lo_16655, _hi_16656, _D_bucket_prev_16633, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_dense_16695, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, _D_bucket_16632, _count_16654, _condition_16661, finch_size(D, 0), finch_size(_D_reached_16657, 0), finch_size(_D_bucket_16632, 0))
                                    _D_reached_16657 = glam_release!(_D_reached_16657, glam_args)
                                    _count_16654 = glam_release!(_count_16654, glam_args)
                                end
                                _condition_16661 = glam_release!(_condition_16661, glam_args)
                                break
                            end
                            _condition_16661 = glam_release!(_condition_16661, glam_args)
                            __active_16667_in_alt_16700 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16667_in_alt_16700, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_6a9add2229094d9496d11406b4faef3a(__active_16667_in_dense_16695, __D_bucket_16632_prev_16668, __active_16667_alt_16693, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, __active_16667_in_alt_16700)
                            __active_16667_in_dense_16695 = glam_release!(__active_16667_in_dense_16695, glam_args)
                            _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                            _D_bucket_prev_16633 = glam_release!(_D_bucket_prev_16633, glam_args)
                            if __active_16667_in_alt_16700[]
                                __active_16667_in_alt_16700 = glam_release!(__active_16667_in_alt_16700, glam_args)
                                _active_16667 = glam_release!(_active_16667, glam_args)
                                _active_16667 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16667_alt_16693, 0), ))
                                (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, ) = kernel_08b9fd5a090a479da1bbfdd61a497568(__active_16667_alt_16693, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16669, _bucket_16652, _delta_16630, _hi_16656, _lo_16655, _start_16631, D, _active_16667, finch_size(__active_16667_alt_16693, 0))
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
                        (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_d1a47801c9a348c190237ac5e86f52c8(D, _lo_16655, _hi_16656, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, _D_bucket_16632, finch_size(D, 0))
                        _hi_16656 = glam_release!(_hi_16656, glam_args)
                        _lo_16655 = glam_release!(_lo_16655, glam_args)
                        if __active_16669_in_dense_16703[]
                            __active_16669_in_dense_16703 = glam_release!(__active_16669_in_dense_16703, glam_args)
                            _active_16669 = glam_release!(_active_16669, glam_args)
                            _active_16669 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_16632_prev_16668, 0), ))
                            __active_16669_nnz_16706 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            __active_16669_use_dense_16704 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_16669_to_sparse_16705 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_to_sparse_16705, __active_16669_use_dense_16704, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_bcbd963a05c94b23a24e9ebc22fd5f99(__D_bucket_16632_prev_16668, _D_bucket_16632, __active_16669_alt_16701, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _start_16631, D, _active_16669, __active_16669_nnz_16706, __active_16669_use_dense_16704, __active_16669_to_sparse_16705, finch_size(__D_bucket_16632_prev_16668, 0), finch_size(_active_16669, 0))
                            __active_16669_nnz_16706 = glam_release!(__active_16669_nnz_16706, glam_args)
                            if __active_16669_to_sparse_16705[]
                                __active_16669_to_sparse_16705 = glam_release!(__active_16669_to_sparse_16705, glam_args)
                                __active_16669_alt_16701 = glam_release!(__active_16669_alt_16701, glam_args)
                                __active_16669_alt_16701 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16669, 0), ))
                                (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_use_dense_16704, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_b575c5e1b6f546d48b4408541616bf93(_active_16669, __D_bucket_16632_prev_16668, __active_16669_use_dense_16704, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _start_16631, D, __active_16669_alt_16701, finch_size(_active_16669, 0))
                            else
                                __active_16669_to_sparse_16705 = glam_release!(__active_16669_to_sparse_16705, glam_args)
                            end
                        else
                            __active_16669_in_dense_16703 = glam_release!(__active_16669_in_dense_16703, glam_args)
                            __active_16669_alt_16701 = glam_release!(__active_16669_alt_16701, glam_args)
                            __active_16669_alt_16701 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_16632_prev_16668, 0), ))
                            (__D_bucket_16632_prev_16668, __active_16669_alt_16701, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_58f48b0c81c548219cbed893a0b98c75(__D_bucket_16632_prev_16668, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, __active_16669_alt_16701, finch_size(__D_bucket_16632_prev_16668, 0))
                            __active_16669_stored_16707 = glam_dimension_size(__active_16669_alt_16701, 0)
                            __active_16669_use_dense_16704 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_use_dense_16704, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_765b494ebc434849b7f66553b1ecaec6(__active_16669_stored_16707, __active_16669_alt_16701, __D_bucket_16632_prev_16668, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, __active_16669_use_dense_16704)
                            __active_16669_stored_16707 = glam_release!(__active_16669_stored_16707, glam_args)
                            if __active_16669_use_dense_16704[]
                                _active_16669 = glam_release!(_active_16669, glam_args)
                                _active_16669 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16669_alt_16701, 0), ))
                                (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_use_dense_16704, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_ac2d2f6a70ee49a891f61759fca25420(__active_16669_alt_16701, __D_bucket_16632_prev_16668, __active_16669_use_dense_16704, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _start_16631, D, _active_16669, finch_size(__active_16669_alt_16701, 0))
                            end
                        end
                        __active_16669_in_dense_16703 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, __active_16669_use_dense_16704, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_bf2ef4aebab74e3f86613d19a342fb3d(__active_16669_use_dense_16704, __D_bucket_16632_prev_16668, __active_16669_alt_16701, _D_bucket_16632, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, __active_16669_in_dense_16703)
                        if __active_16669_use_dense_16704[]
                            __active_16669_use_dense_16704 = glam_release!(__active_16669_use_dense_16704, glam_args)
                            _D_reached_heavy_16659 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_16639, 1), ))
                            (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_reached_heavy_16659, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_eddc54663e3b4f888ce93638b4cc884b(_active_16669, _D_bucket_16632, __D_bucket_16632_prev_16668, _G_H_16639, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_L_16636, _active_16667, _bucket_16652, _delta_16630, _start_16631, D, _D_reached_heavy_16659, finch_size(_active_16669, 0), finch_size(_G_H_16639, 1))
                            _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                        else
                            __active_16669_use_dense_16704 = glam_release!(__active_16669_use_dense_16704, glam_args)
                            _D_reached_heavy_16659 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_16639, 1), ))
                            (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _D_reached_heavy_16659, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, ) = kernel_97534e0fec634ee98de120e6b8dbb5e2(__active_16669_alt_16701, _D_bucket_16632, __D_bucket_16632_prev_16668, _G_H_16639, __active_16669_in_dense_16703, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _delta_16630, _start_16631, D, _D_reached_heavy_16659, finch_size(__active_16669_alt_16701, 0), finch_size(_G_H_16639, 1))
                            _D_bucket_16632 = glam_release!(_D_bucket_16632, glam_args)
                        end
                        _remaining_16653 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16662 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _bucket_16652, _condition_16662, _delta_16630, _start_16631, D, ) = kernel_213688eb4ee147e48bfcb78154fc626c(D, _D_reached_heavy_16659, _bucket_16652, _start_16631, _delta_16630, __D_bucket_16632_prev_16668, __active_16669_alt_16701, __active_16669_in_dense_16703, _G_H_16639, _G_L_16636, _active_16667, _active_16669, _remaining_16653, _condition_16662, finch_size(D, 0), finch_size(_D_reached_heavy_16659, 0))
                        _D_reached_heavy_16659 = glam_release!(_D_reached_heavy_16659, glam_args)
                        _remaining_16653 = glam_release!(_remaining_16653, glam_args)
                    end
                    _condition_16662 = glam_release!(_condition_16662, glam_args)
                    break
                end
                _condition_16662 = glam_release!(_condition_16662, glam_args)
                __active_16669_in_alt_16708 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_16669_in_alt_16708, D, ) = kernel_640670002f764f0d88f084dd3c6f61a8(__active_16669_in_dense_16703, D, __active_16669_in_alt_16708)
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
        (_changed_16769, D, G, ) = kernel_2144af2edd3a4a32bc16e678cee58309(D, G, _changed_16769)
        while _changed_16769[]
            _changed_16769 = glam_release!(_changed_16769, glam_args)
            _D_prev_16670 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_16676 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_16670, _init_arg_16676, D, G, ) = kernel_bf11fb0b197d4bbb9426de3923aa4157(D, G, _D_prev_16670, _init_arg_16676, finch_size(D, 0))
            _active_16671 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16676[]))), Int(_init_arg_16676[])))
            _init_arg_16676 = glam_release!(_init_arg_16676, glam_args)
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_16710 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_16670, _init_arg_16710, D, G, ) = kernel_c42b31bc29554a7780ab9eb219fe8a98(D, G, _active_16671, _D_prev_16670, D_new, _init_arg_16710, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _active_16671 = glam_release!(_active_16671, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_16671_alt_16709 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16710[]))), Int(_init_arg_16710[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16710[])), Finch.PlusOneVector(Int64[])))
            _init_arg_16710 = glam_release!(_init_arg_16710, glam_args)
            __active_16671_in_dense_16711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_16762 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _changed_16762, D, G, ) = kernel_0d8386fe47bd4d228a74e66fa861a0cf(__active_16671_alt_16709, _D_prev_16670, D, G, __active_16671_in_dense_16711, _changed_16762)
            while _changed_16762[]
                _changed_16762 = glam_release!(_changed_16762, glam_args)
                _active_16671 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16670, 0), ))
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16670, 0), ))
                (__active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _active_16671, D, G, ) = kernel_3114d657893c40329904a6a3023a72c0(_D_prev_16670, D, G, __active_16671_alt_16709, __active_16671_in_dense_16711, _active_16671, D_new, finch_size(_D_prev_16670, 0), finch_size(G, 1), finch_size(_active_16671, 0), finch_size(D_new, 0))
                D_new = glam_release!(D_new, glam_args)
                _G_T_16742 = glam_transpose(G, (1, 0,))
                _G_stored_16744 = glam_dimension_size(G, 1)
                __G_T_16742_stored_16743 = glam_dimension_size(_G_T_16742, 1)
                __G_T_16748_stored_16750 = glam_dimension_size(_G_T_16742, 1)
                _changed_16755 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, _changed_16755, D, G, ) = kernel_d5e262e11c7d4b729f5463b5cb929e2f(__G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, _changed_16755)
                while _changed_16755[]
                    _changed_16755 = glam_release!(_changed_16755, glam_args)
                    __D_prev_16670_prev_16756 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16670, 0), ))
                    (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_cced8f0860ff4b51ae72bcff7cfee6ce(_D_prev_16670, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _G_T_16742, _G_stored_16744, _active_16671, D, G, __D_prev_16670_prev_16756, finch_size(_D_prev_16670, 0))
                    if __active_16671_in_dense_16711[]
                        __active_16671_in_dense_16711 = glam_release!(__active_16671_in_dense_16711, glam_args)
                        _active_16671 = glam_release!(_active_16671, glam_args)
                        _active_16671 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16670, 0), ))
                        __active_16671_nnz_16714 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_16671_use_dense_16712 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_16671_to_sparse_16713 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_to_sparse_16713, __active_16671_use_dense_16712, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_7a0af54a94b64511a5e530fa4ac1c492(_D_prev_16670, D, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, _G_T_16742, _G_stored_16744, G, _active_16671, __active_16671_nnz_16714, __active_16671_use_dense_16712, __active_16671_to_sparse_16713, finch_size(_D_prev_16670, 0), finch_size(_active_16671, 0))
                        __active_16671_nnz_16714 = glam_release!(__active_16671_nnz_16714, glam_args)
                        if __active_16671_to_sparse_16713[]
                            __active_16671_to_sparse_16713 = glam_release!(__active_16671_to_sparse_16713, glam_args)
                            __active_16671_alt_16709 = glam_release!(__active_16671_alt_16709, glam_args)
                            __active_16671_alt_16709 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16671, 0), ))
                            (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_use_dense_16712, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_c48e040e08b1453188eb7ca36e2849d0(_active_16671, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_use_dense_16712, _D_prev_16670, _G_T_16742, _G_stored_16744, D, G, __active_16671_alt_16709, finch_size(_active_16671, 0))
                        else
                            __active_16671_to_sparse_16713 = glam_release!(__active_16671_to_sparse_16713, glam_args)
                        end
                    else
                        __active_16671_in_dense_16711 = glam_release!(__active_16671_in_dense_16711, glam_args)
                        __active_16671_alt_16709 = glam_release!(__active_16671_alt_16709, glam_args)
                        __active_16671_alt_16709 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_16670, 0), ))
                        (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_792e8a6e5a3d42c982ca033760e9da04(_D_prev_16670, D, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, _G_T_16742, _G_stored_16744, _active_16671, G, __active_16671_alt_16709, finch_size(_D_prev_16670, 0))
                        __active_16671_stored_16715 = glam_dimension_size(__active_16671_alt_16709, 0)
                        __active_16671_use_dense_16712 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_use_dense_16712, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_f0b934cdd9d3497d9aeabadc75fdc9b0(__active_16671_stored_16715, __active_16671_alt_16709, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, __active_16671_use_dense_16712)
                        __active_16671_stored_16715 = glam_release!(__active_16671_stored_16715, glam_args)
                        if __active_16671_use_dense_16712[]
                            _active_16671 = glam_release!(_active_16671, glam_args)
                            _active_16671 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16671_alt_16709, 0), ))
                            (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_use_dense_16712, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_5aea04f9a2984bb3b4a4789f4ef58e91(__active_16671_alt_16709, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_use_dense_16712, _D_prev_16670, _G_T_16742, _G_stored_16744, D, G, _active_16671, finch_size(__active_16671_alt_16709, 0))
                        end
                    end
                    __active_16671_in_dense_16711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, __active_16671_use_dense_16712, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_45bad5c7b05740019b52df5d42bea1dd(__active_16671_use_dense_16712, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, __active_16671_in_dense_16711)
                    if __active_16671_use_dense_16712[]
                        __active_16671_use_dense_16712 = glam_release!(__active_16671_use_dense_16712, glam_args)
                        _push_pull_cost_16745 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_16746 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_16747 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, _push_pull_condition_16747, D, G, ) = kernel_1b81849eefc543019136ee72c3976a34(_active_16671, D, _D_prev_16670, _G_T_16742, __G_T_16742_stored_16743, G, _G_stored_16744, __D_prev_16670_prev_16756, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _push_pull_cost_16745, _push_pull_cost_16746, _push_pull_condition_16747, finch_size(_active_16671, 0))
                        _push_pull_cost_16745 = glam_release!(_push_pull_cost_16745, glam_args)
                        _push_pull_cost_16746 = glam_release!(_push_pull_cost_16746, glam_args)
                        if _push_pull_condition_16747[]
                            _push_pull_condition_16747 = glam_release!(_push_pull_condition_16747, glam_args)
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_16742, 0), ))
                            _short_circuit_21164 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, D_new, G, ) = kernel_7b581e73419849528329c7e6438bbca2(_active_16671, _G_T_16742, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_stored_16744, D, G, D_new, _short_circuit_21164, finch_size(_active_16671, 0), finch_size(_G_T_16742, 0))
                            _short_circuit_21164 = glam_release!(_short_circuit_21164, glam_args)
                        else
                            _push_pull_condition_16747 = glam_release!(_push_pull_condition_16747, glam_args)
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, D_new, G, ) = kernel_189b310cd83d405399763f4a1dc94e59(_active_16671, G, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, D, D_new, finch_size(_active_16671, 0), finch_size(G, 1))
                        end
                    else
                        __active_16671_use_dense_16712 = glam_release!(__active_16671_use_dense_16712, glam_args)
                        (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, G, ) = kernel_2df59a0adfac44a3bc3116001acd706a(__active_16671_alt_16709, D, _D_prev_16670, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_in_dense_16711, _G_T_16742, _G_stored_16744, _active_16671, G, finch_size(__active_16671_alt_16709, 0))
                        ___active_16671_alt_16709_stored_16749 = glam_dimension_size(__active_16671_alt_16709, 0)
                        _push_pull_cost_16752 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_16753 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_16754 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, _push_pull_condition_16754, D, G, ) = kernel_9e62bff36fef469b9b3edcf6035f6c61(_G_T_16742, ___active_16671_alt_16709_stored_16749, __G_T_16748_stored_16750, G, _G_stored_16744, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _active_16671, D, _push_pull_cost_16752, _push_pull_cost_16753, _push_pull_condition_16754)
                        ___active_16671_alt_16709_stored_16749 = glam_release!(___active_16671_alt_16709_stored_16749, glam_args)
                        _push_pull_cost_16752 = glam_release!(_push_pull_cost_16752, glam_args)
                        _push_pull_cost_16753 = glam_release!(_push_pull_cost_16753, glam_args)
                        if _push_pull_condition_16754[]
                            _push_pull_condition_16754 = glam_release!(_push_pull_condition_16754, glam_args)
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_16742, 0), ))
                            _short_circuit_21278 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, D_new, G, ) = kernel_97440033099a44a885fad24723b60f18(__active_16671_alt_16709, _G_T_16742, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_in_dense_16711, _D_prev_16670, _G_stored_16744, _active_16671, D, G, D_new, _short_circuit_21278, finch_size(__active_16671_alt_16709, 0), finch_size(_G_T_16742, 0))
                            _short_circuit_21278 = glam_release!(_short_circuit_21278, glam_args)
                        else
                            _push_pull_condition_16754 = glam_release!(_push_pull_condition_16754, glam_args)
                            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            (__D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, D_new, G, ) = kernel_502f6cb3f0f346b38695ababa2277249(__active_16671_alt_16709, G, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, D, D_new, finch_size(__active_16671_alt_16709, 0), finch_size(G, 1))
                        end
                    end
                    __D_prev_16670_changed_16758 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_16761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_16755 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _D_prev_16670, _G_T_16742, _G_stored_16744, _active_16671, _changed_16755, D, G, ) = kernel_92e1f1693cb64c9c8e0d605046151a3f(D, D_new, _D_prev_16670, __D_prev_16670_prev_16756, __G_T_16742_stored_16743, __G_T_16748_stored_16750, __active_16671_alt_16709, __active_16671_in_dense_16711, _G_T_16742, _G_stored_16744, _active_16671, G, __D_prev_16670_changed_16758, _D_changed_16761, _changed_16755, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_16670, 0))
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
            (__active_16671_in_alt_16716, D, ) = kernel_640670002f764f0d88f084dd3c6f61a8(__active_16671_in_dense_16711, D, __active_16671_in_alt_16716)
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
