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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#20544 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#20545 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#20545, D, G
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
    Finch.@finch_kernel function kernel_56a21e0705c447bc95f6b8e9ebe77e7e(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#20528 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#20543 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#20543, #delta#20514, #start#20515, D, G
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
    Finch.@finch_kernel function kernel_85b685dec94c4dfcbdda7c45411d4114(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
# arguments: #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20529 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#20530 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20535 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#20529, #condition#20535, #delta#20514, #start#20515, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ba62c10fc7744205b7a229bf565946fa(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20581_stored#20583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20581 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20529 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20535 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#20557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#20581_stored#20583, #G_T#20581, #G_nonfill#20557, #G_stored#20584, #bucket#20529, #condition#20535, #delta#20514, #start#20515, D, G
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
    Finch.@finch_kernel function kernel_14005e672e57492a8d664dec4a0449b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

# block kernel 4
# arguments: #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#20529 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20581_stored#20583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20581 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#20557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20533 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#20531 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20534 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20581_stored#20583, #D_frontier#20516, #G_T#20581, #G_nonfill#20557, #G_stored#20584, #bucket#20529, #condition#20534, #delta#20514, #hi#20533, #lo#20532, #start#20515, D, G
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
    Finch.@finch_kernel function kernel_26d6ba1cc27349f39f1e7b21eea18755(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v23)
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

# block kernel 5
# arguments: #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20581_stored#20583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20581 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#20557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20529 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20533 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#20516_prev#20546 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#20516_prev#20546, ##G_T#20581_stored#20583, #D_frontier#20516, #G_T#20581, #G_nonfill#20557, #G_stored#20584, #bucket#20529, #delta#20514, #hi#20533, #lo#20532, #start#20515, D, G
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
    Finch.@finch_kernel function kernel_53963ae889c6443c8a5b1a7e7409e4e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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

# block kernel 6
# arguments: #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#20581 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#20516_stored#20582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20581_stored#20583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#20516_prev#20546 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#20557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#20529 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20533 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#20585 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20587 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#20516_prev#20546, ##G_T#20581_stored#20583, #D_frontier#20516, #G_T#20581, #G_nonfill#20557, #G_stored#20584, #bucket#20529, #delta#20514, #hi#20533, #lo#20532, #push_pull_condition#20587, #start#20515, D, G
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
    Finch.@finch_kernel function kernel_1ffd25a83d84472fb655af8262c138b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v14[] <= v15[])
        return v6,v3,v0,v1,v7,v5,v8,v9,v10,v11,v16,v12,v13,v4
    end
end)

# block kernel 7
# arguments: #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#20581 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#20516_prev#20546 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20581_stored#20583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#20557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20529 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20533 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20517 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#20913 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#20516_prev#20546, ##G_T#20581_stored#20583, #D_reached#20517, #G_T#20581, #G_nonfill#20557, #G_stored#20584, #bucket#20529, #delta#20514, #hi#20533, #lo#20532, #start#20515, D, G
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
    Finch.@finch_kernel function kernel_94c3a165dde14076b31b1fb1d309320c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 8
# arguments: #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#20516_prev#20546 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20581_stored#20583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20581 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#20557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20529 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20533 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20517 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#20516_prev#20546, ##G_T#20581_stored#20583, #D_reached#20517, #G_T#20581, #G_nonfill#20557, #G_stored#20584, #bucket#20529, #delta#20514, #hi#20533, #lo#20532, #start#20515, D, G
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
    Finch.@finch_kernel function kernel_d2d5db36231f45a3951cab3021c4f316(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

# block kernel 9
# arguments: #D_reached#20517 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#20532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20533 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#20516_prev#20546 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20581_stored#20583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20581 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#20557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20529 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#20531 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20534 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#20516_prev#20546, ##G_T#20581_stored#20583, #D_frontier#20516, #D_reached#20517, #G_T#20581, #G_nonfill#20557, #G_stored#20584, #bucket#20529, #condition#20534, #delta#20514, #hi#20533, #lo#20532, #start#20515, D, G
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
    Finch.@finch_kernel function kernel_ed2bbb5a798b4d72977bc2f1719329c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v28,v29)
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

# block kernel 10
# arguments: ##D_frontier#20516_prev#20546 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#20557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20517 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#20532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20533 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20581_stored#20583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20581 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20529 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#20547 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#20558 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#20517_new#20555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20517_merged#20556 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#20531 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20534 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#20516_prev#20546, ##G_T#20581_stored#20583, #D_frontier#20516, #D_reached#20517, #G_T#20581, #G_nonfill#20557, #G_stored#20584, #bucket#20529, #condition#20534, #delta#20514, #hi#20533, #lo#20532, #start#20515, D, G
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
    Finch.@finch_kernel function kernel_a4d3efaa2d05484a9a49514a46fcb013(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v34,v35,v36,v37,v40,v41)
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

# block kernel 11
# arguments: #bucket#20529 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20581_stored#20583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20581 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#20557 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#20584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#20530 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20535 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20581_stored#20583, #G_T#20581, #G_nonfill#20557, #G_stored#20584, #bucket#20529, #condition#20535, #delta#20514, #start#20515, D, G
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
    Finch.@finch_kernel function kernel_695cbeba97cb4ef484f53277a1cc72e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 12
# arguments: #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#20522 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#20525 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20536 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#20537 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20542 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#20525, #G_L#20522, #bucket#20536, #condition#20542, #delta#20514, #start#20515, D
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
    Finch.@finch_kernel function kernel_b6e20bf338ff47909b649eff2c5574e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 13
# arguments: #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#20536 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#20525 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20522 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#20538 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20541 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#20516, #G_H#20525, #G_L#20522, #bucket#20536, #condition#20541, #delta#20514, #hi#20540, #lo#20539, #start#20515, D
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
    Finch.@finch_kernel function kernel_3fda83dbf7ae43809a0e986e8aba5d60(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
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

# block kernel 14
# arguments: #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#20522 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#20525 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20536 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#20516_prev#20548 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20517 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#20538 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20541 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#20522_nonfill#20573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#20516_prev#20548, ##G_L#20522_nonfill#20573, #D_frontier#20516, #D_reached#20517, #G_H#20525, #G_L#20522, #bucket#20536, #condition#20541, #delta#20514, #hi#20540, #lo#20539, #start#20515, D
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
    Finch.@finch_kernel function kernel_8cb1773878c3481f85c6887d83053256(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v22,v23,v24,v25)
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

# block kernel 15
# arguments: ##D_frontier#20516_prev#20548 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20522_nonfill#20573 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#20522 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20517 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#20539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#20525 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20536 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#20549 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#20574 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#20517_new#20571 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20517_merged#20572 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#20538 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20541 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#20516_prev#20548, ##G_L#20522_nonfill#20573, #D_frontier#20516, #D_reached#20517, #G_H#20525, #G_L#20522, #bucket#20536, #condition#20541, #delta#20514, #hi#20540, #lo#20539, #start#20515, D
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
    Finch.@finch_kernel function kernel_298fdd7289dd4d67839844fe16929f25(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v32,v33,v34,v35,v38,v39)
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

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#20525 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20536 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#20522 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20517 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#20537 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20542 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_H#20525_nonfill#20569 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#20522_nonfill#20563 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#20516_prev#20550, ##D_reached#20517_last#20552, ##G_H#20525_nonfill#20569, ##G_L#20522_nonfill#20563, #G_H#20525, #G_L#20522, #bucket#20536, #condition#20542, #delta#20514, #start#20515, D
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
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_b6dd01e47db74b0db4d15029c8b08365(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v8 .= Inf
        for v28 = 1:v14
            for v29 = 1:v15
                if !isequal(ifelse(Finch.and((v0[v29,v28] >= v1[]),(v0[v29,v28] < v2[])),v0[v29,v28],Inf),Inf)
                    v8[v29,v28] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v29,v28] >= v1[]),(v0[v29,v28] < v2[])),v0[v29,v28],Inf)
                end
            end
        end
        v9 .= Inf
        for v30 = 1:v20
            for v31 = 1:v21
                if !isequal(v8[v31,v30],Inf)
                    for v32 = 1:v17
                        if !isequal((v8[v31,v30] + v3[v32,v31]),Inf)
                            v9[v32,v30] <<min>>= (v8[v31,v30] + v3[v32,v31])
                        end
                    end
                end
            end
        end
        for v33 = 1:v22
            for v34 = 1:v23
                v0[v34,v33] <<min>>= v9[v34,v33]
            end
        end
        v4[] += 1
        v10 .= 0
        for v35 = 1:v14
            for v36 = 1:v15
                v10[] += Finch.and((v0[v36,v35] >= (v5[] + (v4[] * v6[]))),!isequal(v0[v36,v35],Inf))
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        v12 .= false
        for v37 = 1:v16
            for v38 = 1:v17
                if !isequal(!isequal(v3[v38,v37],Inf),false)
                    v12[v38,v37] <<Finch.initwrite(false)>>= !isequal(v3[v38,v37],Inf)
                end
            end
        end
        v13 .= false
        for v39 = 1:v18
            for v40 = 1:v19
                if !isequal(!isequal(v7[v40,v39],Inf),false)
                    v13[v40,v39] <<Finch.initwrite(false)>>= !isequal(v7[v40,v39],Inf)
                end
            end
        end
        return v8,v9,v12,v13,v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 17
# arguments: #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#20536 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#20516_prev#20550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20517_last#20552 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#20525_nonfill#20569 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#20522_nonfill#20563 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#20525 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20522 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#20538 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20541 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#20516_prev#20550, ##D_reached#20517_last#20552, ##G_H#20525_nonfill#20569, ##G_L#20522_nonfill#20563, #D_frontier#20516, #G_H#20525, #G_L#20522, #bucket#20536, #condition#20541, #delta#20514, #hi#20540, #lo#20539, #start#20515, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_450d05e6228c4acb91e711325d2ded48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v29,v30)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        for v31 = 1:v15
            for v32 = 1:v16
                if !isequal(ifelse(Finch.and((v3[v32,v31] >= v10[]),(v3[v32,v31] < v11[])),v3[v32,v31],Inf),Inf)
                    v12[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v32,v31] >= v10[]),(v3[v32,v31] < v11[])),v3[v32,v31],Inf)
                end
            end
        end
        v13 .= 0
        for v33 = 1:v29
            for v34 = 1:v30
                v13[] += !isequal(v12[v34,v33],Inf)
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v5,v6,v7,v12,v8,v9,v1,v14,v2,v11,v10,v0,v3
    end
end)

# block kernel 18
# arguments: #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#20522 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#20516_prev#20550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20517_last#20552 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#20525_nonfill#20569 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#20522_nonfill#20563 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#20525 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20536 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#20516_prev#20548 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20517 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#20538 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20541 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#20516_prev#20548, ##D_frontier#20516_prev#20550, ##D_reached#20517_last#20552, ##G_H#20525_nonfill#20569, ##G_L#20522_nonfill#20563, #D_frontier#20516, #D_reached#20517, #G_H#20525, #G_L#20522, #bucket#20536, #condition#20541, #delta#20514, #hi#20540, #lo#20539, #start#20515, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v20 = 1
        v33 = 1
        v34 = 1
        v35 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_c44ab73895804cd8ba6b13ccd299d865(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v33,v34,v35,v36)
        v14 .= Inf
        for v37 = 1:v33
            for v38 = 1:v34
                if !isequal(v13[v38,v37],Inf)
                    for v39 = 1:v20
                        if !isequal((v13[v38,v37] + v1[v39,v38]),Inf)
                            v14[v39,v37] <<min>>= (v13[v38,v37] + v1[v39,v38])
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v40 = 1:v35
            for v41 = 1:v36
                if !isequal(ifelse(Finch.and(Finch.and((v14[v41,v40] >= v2[]),(v14[v41,v40] < v3[])),!isequal(min(v14[v41,v40],v4[v41,v40]),v4[v41,v40])),v14[v41,v40],Inf),Inf)
                    v0[v41,v40] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v14[v41,v40] >= v2[]),(v14[v41,v40] < v3[])),!isequal(min(v14[v41,v40],v4[v41,v40]),v4[v41,v40])),v14[v41,v40],Inf)
                end
            end
        end
        for v42 = 1:v35
            for v43 = 1:v36
                v4[v43,v42] <<min>>= v14[v43,v42]
            end
        end
        v15 .= 0
        for v44 = 1:v17
            for v45 = 1:v18
                v15[] += !isequal(v0[v45,v44],Inf)
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v13,v5,v6,v7,v8,v0,v14,v9,v1,v10,v16,v11,v3,v2,v12,v4
    end
end)

# block kernel 19
# arguments: ##D_frontier#20516_prev#20548 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20522_nonfill#20563 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#20522 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20517 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#20539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#20516_prev#20550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20517_last#20552 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#20525_nonfill#20569 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#20525 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20536 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#20549 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#20564 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#20517_new#20561 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20517_merged#20562 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#20538 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20541 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#20516_prev#20548, ##D_frontier#20516_prev#20550, ##D_reached#20517_last#20552, ##G_H#20525_nonfill#20569, ##G_L#20522_nonfill#20563, #D_frontier#20516, #D_reached#20517, #G_H#20525, #G_L#20522, #bucket#20536, #condition#20541, #delta#20514, #hi#20540, #lo#20539, #start#20515, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v26 = 1
        v41 = 1
        v42 = 1
        v43 = 1
        v44 = 1
        v47 = 1
        v48 = 1
    Finch.@finch_kernel function kernel_8924ad8757e8460699080b3c750384bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v26,v41,v42,v43,v44,v47,v48)
        v15 .= false
        for v49 = 1:v21
            for v50 = 1:v22
                if !isequal(!isequal(v0[v50,v49],v1[v50,v49]),false)
                    v15[v50,v49] <<Finch.initwrite(false)>>= !isequal(v0[v50,v49],v1[v50,v49])
                end
            end
        end
        for v51 = 1:v41
            for v52 = 1:v42
                if v15[v52,v51]
                    v0[v52,v51] := v1[v52,v51]
                end
            end
        end
        v16 .= false
        for v53 = 1:v41
            for v54 = 1:v42
                if !isequal(v15[v54,v53],false)
                    for v55 = 1:v26
                        if !isequal(Finch.and(v15[v54,v53],v2[v55,v54]),false)
                            v16[v55,v53] |= Finch.and(v15[v54,v53],v2[v55,v54])
                        end
                    end
                end
            end
        end
        v17 .= Inf
        for v56 = 1:v43
            for v57 = 1:v24
                if !isequal(v1[v57,v56],Inf)
                    for v58 = 1:v44
                        if !isequal((ifelse(v16[Finch.follow(v58),v56],0,Inf) + v1[v57,v56] + v3[v58,v57]),Inf)
                            v17[v58,v56] <<min>>= (ifelse(v16[Finch.follow(v58),v56],0,Inf) + v1[v57,v56] + v3[v58,v57])
                        end
                    end
                end
            end
        end
        v18 .= Inf
        for v59 = 1:v43
            for v60 = 1:v44
                if !isequal(ifelse(v16[v60,v59],v17[v60,v59],v4[v60,v59]),Inf)
                    v18[v60,v59] <<Finch.initwrite(Inf)>>= ifelse(v16[v60,v59],v17[v60,v59],v4[v60,v59])
                end
            end
        end
        v1 .= Inf
        for v61 = 1:v47
            for v62 = 1:v48
                if !isequal(ifelse(Finch.and(Finch.and((v18[v62,v61] >= v5[]),(v18[v62,v61] < v6[])),!isequal(min(v18[v62,v61],v7[v62,v61]),v7[v62,v61])),v18[v62,v61],Inf),Inf)
                    v1[v62,v61] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v18[v62,v61] >= v5[]),(v18[v62,v61] < v6[])),!isequal(min(v18[v62,v61],v7[v62,v61]),v7[v62,v61])),v18[v62,v61],Inf)
                end
            end
        end
        for v63 = 1:v47
            for v64 = 1:v48
                v7[v64,v63] <<min>>= v18[v64,v63]
            end
        end
        v19 .= 0
        for v65 = 1:v23
            for v66 = 1:v24
                v19[] += !isequal(v1[v66,v65],Inf)
            end
        end
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v19[] > 0)
        return v0,v8,v9,v10,v2,v1,v18,v11,v3,v12,v20,v13,v6,v5,v14,v7
    end
end)

# block kernel 20
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#20516_prev#20550 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#20525_nonfill#20569 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#20525 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20517_last#20552 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#20536 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#20515 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#20514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20522_nonfill#20563 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#20522 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#20516 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#20551 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#20570 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#20517_new#20567 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20517_merged#20568 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#20537 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20542 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#20516_prev#20550, ##D_reached#20517_last#20552, ##G_H#20525_nonfill#20569, ##G_L#20522_nonfill#20563, #G_H#20525, #G_L#20522, #bucket#20536, #condition#20542, #delta#20514, #start#20515, D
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
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v24 = 1
        v34 = 1
        v35 = 1
        v36 = 1
        v37 = 1
        v38 = 1
        v41 = 1
        v42 = 1
    Finch.@finch_kernel function kernel_5b2dc285b4964fd8acc03e7766b0e430(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v34,v35,v36,v37,v38,v41,v42)
        v12 .= Inf
        for v43 = 1:v19
            for v44 = 1:v20
                if !isequal(ifelse(Finch.and((v0[v44,v43] >= v1[]),(v0[v44,v43] < v2[])),v0[v44,v43],Inf),Inf)
                    v12[v44,v43] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v44,v43] >= v1[]),(v0[v44,v43] < v2[])),v0[v44,v43],Inf)
                end
            end
        end
        v13 .= false
        for v45 = 1:v21
            for v46 = 1:v22
                if !isequal(!isequal(v3[v46,v45],v12[v46,v45]),false)
                    v13[v46,v45] <<Finch.initwrite(false)>>= !isequal(v3[v46,v45],v12[v46,v45])
                end
            end
        end
        for v47 = 1:v35
            for v48 = 1:v36
                if v13[v48,v47]
                    v3[v48,v47] := v12[v48,v47]
                end
            end
        end
        v14 .= false
        for v49 = 1:v35
            for v50 = 1:v36
                if !isequal(v13[v50,v49],false)
                    for v51 = 1:v24
                        if !isequal(Finch.and(v13[v50,v49],v4[v51,v50]),false)
                            v14[v51,v49] |= Finch.and(v13[v50,v49],v4[v51,v50])
                        end
                    end
                end
            end
        end
        v15 .= Inf
        for v52 = 1:v37
            for v53 = 1:v34
                if !isequal(v12[v53,v52],Inf)
                    for v54 = 1:v38
                        if !isequal((ifelse(v14[Finch.follow(v54),v52],0,Inf) + v12[v53,v52] + v5[v54,v53]),Inf)
                            v15[v54,v52] <<min>>= (ifelse(v14[Finch.follow(v54),v52],0,Inf) + v12[v53,v52] + v5[v54,v53])
                        end
                    end
                end
            end
        end
        v16 .= Inf
        for v55 = 1:v37
            for v56 = 1:v38
                if !isequal(ifelse(v14[v56,v55],v15[v56,v55],v6[v56,v55]),Inf)
                    v16[v56,v55] <<Finch.initwrite(Inf)>>= ifelse(v14[v56,v55],v15[v56,v55],v6[v56,v55])
                end
            end
        end
        for v57 = 1:v41
            for v58 = 1:v42
                v0[v58,v57] <<min>>= v16[v58,v57]
            end
        end
        v7[] += 1
        v17 .= 0
        for v59 = 1:v19
            for v60 = 1:v20
                v17[] += Finch.and((v0[v60,v59] >= (v8[] + (v7[] * v9[]))),!isequal(v0[v60,v59],Inf))
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v3,v16,v4,v10,v5,v11,v7,v18,v9,v8,v0
    end
end)

# block kernel 21
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#20608 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#20608, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a70b151a48f94f9eb0bb99db9e7a3bd5(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 22
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20553 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#20553, D, D_new, G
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
    Finch.@finch_kernel function kernel_0a56d3f3ab884811ab705d566cca6c7c(v0,v1,v2,v3,v4,v5,v7,v10,v11)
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

# block kernel 23
# arguments: ##G_T#20588_stored#20590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#20553 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#20588 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20591 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#20595 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20588_stored#20590, #D_prev#20553, #G_T#20588, #G_stored#20591, #changed#20595, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_56af31d375f64544b77784c06d3e6ffe(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v7,v4,v5,v6
    end
end)

# block kernel 24
# arguments: #D_prev#20553 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20588_stored#20590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20588 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20591 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#20553_prev#20596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#20604 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20554 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#20553_prev#20596, ##G_T#20588_stored#20590, #D_new_prev#20604, #D_prev#20553, #G_T#20588, #G_stored#20591, #active#20554, D, G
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
    Finch.@finch_kernel function kernel_b07023c84b304e68adbccdab84f0dfed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v24,v25)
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

# block kernel 25
# arguments: #active#20554 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#20588 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20554_stored#20589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20588_stored#20590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20591 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#20553_prev#20596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#20604 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20553 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#20592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20593 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#20553_prev#20596, ##G_T#20588_stored#20590, #D_new_prev#20604, #D_prev#20553, #G_T#20588, #G_stored#20591, #active#20554, #push_pull_condition#20594, D, G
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
    Finch.@finch_kernel function kernel_a6f65fd901cd44ca9dc1541193042495(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v10[] <= v11[])
        return v6,v3,v7,v8,v1,v5,v0,v12,v9,v4
    end
end)

# block kernel 26
# arguments: #active#20554 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#20588 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#20553_prev#20596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20588_stored#20590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20604 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20553 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20591 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#21770 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#20553_prev#20596, ##G_T#20588_stored#20590, #D_new_prev#20604, #D_prev#20553, #G_T#20588, #G_stored#20591, D, D_new, G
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
    Finch.@finch_kernel function kernel_1e03114db22345998ae1a343f0705649(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 27
# arguments: #active#20554 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#20553_prev#20596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20588_stored#20590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20604 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20553 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#20588 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20591 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#20553_prev#20596, ##G_T#20588_stored#20590, #D_new_prev#20604, #D_prev#20553, #G_T#20588, #G_stored#20591, D, D_new, G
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
    Finch.@finch_kernel function kernel_85ad11b87aca4e95954b7957c1fd0c61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

# block kernel 28
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20553 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#20553_prev#20596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#20604 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20588_stored#20590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20588 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20591 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#20553_changed#20599 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#20603 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#20607 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#20595 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20588_stored#20590, #D_prev#20553, #G_T#20588, #G_stored#20591, #changed#20595, D, D_new, G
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
    Finch.@finch_kernel function kernel_c1131ae5544842c68cde436d4f84b935(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, fill(Float64(Inf), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))
glam_alloc_9(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1, 1)))
glam_alloc_10(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_10 = glam_pool(typeof(glam_alloc_10(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_20544, _condition_20545, _delta_20514, _start_20515, _ok_20528, _condition_20543, _bucket_20529, _remaining_20530, _condition_20535, _G_T_20581, _G_stored_20584, __G_T_20581_stored_20583, _G_nonfill_20557, _lo_20532, _hi_20533, _D_frontier_20516, _count_20531, _condition_20534, __D_frontier_20516_prev_20546, __D_frontier_20516_stored_20582, _push_pull_cost_20585, _push_pull_cost_20586, _push_pull_condition_20587, _D_reached_20517, _short_circuit_20913, _active_20547, _active_result_20558, __D_reached_20517_new_20555, __D_reached_20517_merged_20556, _G_L_20522, _G_H_20525, _bucket_20536, _remaining_20537, _condition_20542, _lo_20539, _hi_20540, _count_20538, _condition_20541, __D_frontier_20516_prev_20548, __G_L_20522_nonfill_20573, _active_20549, _active_result_20574, __D_reached_20517_new_20571, __D_reached_20517_merged_20572, __G_H_20525_nonfill_20569, __G_L_20522_nonfill_20563, __D_frontier_20516_prev_20550, __D_reached_20517_last_20552, _active_result_20564, __D_reached_20517_new_20561, __D_reached_20517_merged_20562, _active_20551, _active_result_20570, __D_reached_20517_new_20567, __D_reached_20517_merged_20568, _changed_20608, _D_prev_20553, D_new, _G_T_20588, _G_stored_20591, __G_T_20588_stored_20590, _changed_20595, __D_prev_20553_prev_20596, _D_new_prev_20604, _active_20554, __active_20554_stored_20589, _push_pull_cost_20592, _push_pull_cost_20593, _push_pull_condition_20594, _short_circuit_21770, __D_prev_20553_changed_20599, _D_changed_20603, _D_new_changed_20607
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_20544 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_20545 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_20545, D, G, ) = kernel_56a21e0705c447bc95f6b8e9ebe77e7e(S, G, D, _ok_20544, _condition_20545, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_20544 = glam_release!(_ok_20544, glam_args)
    if _condition_20545[]
        _condition_20545 = glam_release!(_condition_20545, glam_args)
        _delta_20514 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_20515 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_20528 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_20543 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_20543, _delta_20514, _start_20515, D, G, ) = kernel_85b685dec94c4dfcbdda7c45411d4114(D, G, _delta_20514, _start_20515, _ok_20528, _condition_20543, finch_size(D, 0), finch_size(D, 1), finch_size(G, 0), finch_size(G, 1))
        _ok_20528 = glam_release!(_ok_20528, glam_args)
        if _condition_20543[]
            _condition_20543 = glam_release!(_condition_20543, glam_args)
            _bucket_20529 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_20530 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_20535 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_20529, _condition_20535, _delta_20514, _start_20515, D, G, ) = kernel_ba62c10fc7744205b7a229bf565946fa(_delta_20514, _start_20515, D, G, _bucket_20529, _remaining_20530, _condition_20535)
            _remaining_20530 = glam_release!(_remaining_20530, glam_args)
            _G_T_20581 = glam_transpose(G, (1, 0,))
            _G_stored_20584 = glam_dimension_size(G, 1)
            __G_T_20581_stored_20583 = glam_dimension_size(_G_T_20581, 1)
            _G_nonfill_20557 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            (__G_T_20581_stored_20583, _G_T_20581, _G_nonfill_20557, _G_stored_20584, _bucket_20529, _condition_20535, _delta_20514, _start_20515, D, G, ) = kernel_14005e672e57492a8d664dec4a0449b4(G, __G_T_20581_stored_20583, _G_T_20581, _G_stored_20584, _bucket_20529, _condition_20535, _delta_20514, _start_20515, D, _G_nonfill_20557, finch_size(G, 0), finch_size(G, 1))
            while _condition_20535[]
                _condition_20535 = glam_release!(_condition_20535, glam_args)
                _lo_20532 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_20533 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_20516 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _count_20531 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_20534 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_20581_stored_20583, _D_frontier_20516, _G_T_20581, _G_nonfill_20557, _G_stored_20584, _bucket_20529, _condition_20534, _delta_20514, _hi_20533, _lo_20532, _start_20515, D, G, ) = kernel_26d6ba1cc27349f39f1e7b21eea18755(_start_20515, _bucket_20529, _delta_20514, D, __G_T_20581_stored_20583, _G_T_20581, _G_nonfill_20557, _G_stored_20584, G, _lo_20532, _hi_20533, _D_frontier_20516, _count_20531, _condition_20534, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1))
                _count_20531 = glam_release!(_count_20531, glam_args)
                while _condition_20534[]
                    _condition_20534 = glam_release!(_condition_20534, glam_args)
                    __D_frontier_20516_prev_20546 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1), ))
                    (__D_frontier_20516_prev_20546, __G_T_20581_stored_20583, _D_frontier_20516, _G_T_20581, _G_nonfill_20557, _G_stored_20584, _bucket_20529, _delta_20514, _hi_20533, _lo_20532, _start_20515, D, G, ) = kernel_53963ae889c6443c8a5b1a7e7409e4e8(_D_frontier_20516, __G_T_20581_stored_20583, _G_T_20581, _G_nonfill_20557, _G_stored_20584, _bucket_20529, _delta_20514, _hi_20533, _lo_20532, _start_20515, D, G, __D_frontier_20516_prev_20546, finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1))
                    __D_frontier_20516_stored_20582 = glam_dimension_size(_D_frontier_20516, 1)
                    _push_pull_cost_20585 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_20586 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_20587 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_20516_prev_20546, __G_T_20581_stored_20583, _D_frontier_20516, _G_T_20581, _G_nonfill_20557, _G_stored_20584, _bucket_20529, _delta_20514, _hi_20533, _lo_20532, _push_pull_condition_20587, _start_20515, D, G, ) = kernel_1ffd25a83d84472fb655af8262c138b4(_D_frontier_20516, _G_T_20581, __D_frontier_20516_stored_20582, __G_T_20581_stored_20583, G, _G_stored_20584, __D_frontier_20516_prev_20546, _G_nonfill_20557, _bucket_20529, _delta_20514, _hi_20533, _lo_20532, _start_20515, D, _push_pull_cost_20585, _push_pull_cost_20586, _push_pull_condition_20587)
                    __D_frontier_20516_stored_20582 = glam_release!(__D_frontier_20516_stored_20582, glam_args)
                    _push_pull_cost_20585 = glam_release!(_push_pull_cost_20585, glam_args)
                    _push_pull_cost_20586 = glam_release!(_push_pull_cost_20586, glam_args)
                    if _push_pull_condition_20587[]
                        _push_pull_condition_20587 = glam_release!(_push_pull_condition_20587, glam_args)
                        _D_reached_20517 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_20516, 0), finch_size(_G_T_20581, 0), ))
                        _short_circuit_20913 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_20516_prev_20546, __G_T_20581_stored_20583, _D_reached_20517, _G_T_20581, _G_nonfill_20557, _G_stored_20584, _bucket_20529, _delta_20514, _hi_20533, _lo_20532, _start_20515, D, G, ) = kernel_94c3a165dde14076b31b1fb1d309320c(_D_frontier_20516, _G_T_20581, __D_frontier_20516_prev_20546, __G_T_20581_stored_20583, _G_nonfill_20557, _G_stored_20584, _bucket_20529, _delta_20514, _hi_20533, _lo_20532, _start_20515, D, G, _D_reached_20517, _short_circuit_20913, finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1), finch_size(_G_T_20581, 0))
                        _D_frontier_20516 = glam_release!(_D_frontier_20516, glam_args)
                        _short_circuit_20913 = glam_release!(_short_circuit_20913, glam_args)
                    else
                        _push_pull_condition_20587 = glam_release!(_push_pull_condition_20587, glam_args)
                        _D_reached_20517 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_20516, 0), finch_size(G, 1), ))
                        (__D_frontier_20516_prev_20546, __G_T_20581_stored_20583, _D_reached_20517, _G_T_20581, _G_nonfill_20557, _G_stored_20584, _bucket_20529, _delta_20514, _hi_20533, _lo_20532, _start_20515, D, G, ) = kernel_d2d5db36231f45a3951cab3021c4f316(_D_frontier_20516, G, __D_frontier_20516_prev_20546, __G_T_20581_stored_20583, _G_T_20581, _G_nonfill_20557, _G_stored_20584, _bucket_20529, _delta_20514, _hi_20533, _lo_20532, _start_20515, D, _D_reached_20517, finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1), finch_size(G, 1))
                        _D_frontier_20516 = glam_release!(_D_frontier_20516, glam_args)
                    end
                    _D_frontier_20516 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_reached_20517, 0), finch_size(_D_reached_20517, 1), ))
                    _count_20531 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_20534 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_20516_prev_20546, __G_T_20581_stored_20583, _D_frontier_20516, _D_reached_20517, _G_T_20581, _G_nonfill_20557, _G_stored_20584, _bucket_20529, _condition_20534, _delta_20514, _hi_20533, _lo_20532, _start_20515, D, G, ) = kernel_ed2bbb5a798b4d72977bc2f1719329c6(_D_reached_20517, _lo_20532, _hi_20533, D, __D_frontier_20516_prev_20546, __G_T_20581_stored_20583, _G_T_20581, _G_nonfill_20557, _G_stored_20584, _bucket_20529, _delta_20514, _start_20515, G, _D_frontier_20516, _count_20531, _condition_20534, finch_size(_D_reached_20517, 0), finch_size(_D_reached_20517, 1), finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1))
                    _count_20531 = glam_release!(_count_20531, glam_args)
                    while _condition_20534[]
                        _condition_20534 = glam_release!(_condition_20534, glam_args)
                        _active_20547 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_frontier_20516_prev_20546, 0), finch_size(__D_frontier_20516_prev_20546, 1), ))
                        _active_result_20558 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_frontier_20516_prev_20546, 0), finch_size(__D_frontier_20516_prev_20546, 1), ))
                        __D_reached_20517_new_20555 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_20516_prev_20546, 0), finch_size(__D_frontier_20516_prev_20546, 1), ))
                        __D_reached_20517_merged_20556 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_20516_prev_20546, 0), finch_size(__D_frontier_20516_prev_20546, 1), ))
                        _count_20531 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_20534 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_20517, glam_args)
                        (__D_frontier_20516_prev_20546, __G_T_20581_stored_20583, _D_frontier_20516, _D_reached_20517, _G_T_20581, _G_nonfill_20557, _G_stored_20584, _bucket_20529, _condition_20534, _delta_20514, _hi_20533, _lo_20532, _start_20515, D, G, ) = kernel_a4d3efaa2d05484a9a49514a46fcb013(__D_frontier_20516_prev_20546, _D_frontier_20516, _G_nonfill_20557, G, _D_reached_20517, _lo_20532, _hi_20533, D, __G_T_20581_stored_20583, _G_T_20581, _G_stored_20584, _bucket_20529, _delta_20514, _start_20515, _active_20547, _active_result_20558, __D_reached_20517_new_20555, __D_reached_20517_merged_20556, _count_20531, _condition_20534, finch_size(__D_frontier_20516_prev_20546, 0), finch_size(__D_frontier_20516_prev_20546, 1), finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1), finch_size(_G_nonfill_20557, 1), finch_size(_active_20547, 0), finch_size(_active_20547, 1), finch_size(_active_result_20558, 0), finch_size(_active_result_20558, 1), finch_size(__D_reached_20517_merged_20556, 0), finch_size(__D_reached_20517_merged_20556, 1))
                        __D_reached_20517_new_20555 = glam_release!(__D_reached_20517_new_20555, glam_args)
                        _active_20547 = glam_release!(_active_20547, glam_args)
                        _active_result_20558 = glam_release!(_active_result_20558, glam_args)
                        _count_20531 = glam_release!(_count_20531, glam_args)
                    end
                    _condition_20534 = glam_release!(_condition_20534, glam_args)
                    break
                end
                _condition_20534 = glam_release!(_condition_20534, glam_args)
                _remaining_20530 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_20535 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_20581_stored_20583, _G_T_20581, _G_nonfill_20557, _G_stored_20584, _bucket_20529, _condition_20535, _delta_20514, _start_20515, D, G, ) = kernel_695cbeba97cb4ef484f53277a1cc72e2(_bucket_20529, D, _start_20515, _delta_20514, __G_T_20581_stored_20583, _G_T_20581, _G_nonfill_20557, _G_stored_20584, G, _remaining_20530, _condition_20535, finch_size(D, 0), finch_size(D, 1))
                _D_frontier_20516 = glam_release!(_D_frontier_20516, glam_args)
                _hi_20533 = glam_release!(_hi_20533, glam_args)
                _lo_20532 = glam_release!(_lo_20532, glam_args)
                _remaining_20530 = glam_release!(_remaining_20530, glam_args)
            end
            _condition_20535 = glam_release!(_condition_20535, glam_args)
            __G_T_20581_stored_20583 = glam_release!(__G_T_20581_stored_20583, glam_args)
            _G_T_20581 = glam_release!(_G_T_20581, glam_args)
            _G_nonfill_20557 = glam_release!(_G_nonfill_20557, glam_args)
            _G_stored_20584 = glam_release!(_G_stored_20584, glam_args)
            _bucket_20529 = glam_release!(_bucket_20529, glam_args)
            _delta_20514 = glam_release!(_delta_20514, glam_args)
            _start_20515 = glam_release!(_start_20515, glam_args)
        else
            _condition_20543 = glam_release!(_condition_20543, glam_args)
            _G_L_20522 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_20525 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_20536 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_20537 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_20542 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_20525, _G_L_20522, _bucket_20536, _condition_20542, _delta_20514, _start_20515, D, ) = kernel_b6e20bf338ff47909b649eff2c5574e4(_delta_20514, G, _start_20515, D, _G_L_20522, _G_H_20525, _bucket_20536, _remaining_20537, _condition_20542, finch_size(G, 0), finch_size(G, 1))
            _remaining_20537 = glam_release!(_remaining_20537, glam_args)
            while _condition_20542[]
                _condition_20542 = glam_release!(_condition_20542, glam_args)
                _lo_20539 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_20540 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_20516 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _count_20538 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_20541 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_20516, _G_H_20525, _G_L_20522, _bucket_20536, _condition_20541, _delta_20514, _hi_20540, _lo_20539, _start_20515, D, ) = kernel_3fda83dbf7ae43809a0e986e8aba5d60(_start_20515, _bucket_20536, _delta_20514, D, _G_H_20525, _G_L_20522, _lo_20539, _hi_20540, _D_frontier_20516, _count_20538, _condition_20541, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1))
                _count_20538 = glam_release!(_count_20538, glam_args)
                while _condition_20541[]
                    _condition_20541 = glam_release!(_condition_20541, glam_args)
                    __D_frontier_20516_prev_20548 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1), ))
                    _D_reached_20517 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1), ))
                    _count_20538 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_20541 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __G_L_20522_nonfill_20573 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_20522, 0), finch_size(_D_frontier_20516, 1), ))
                    __D_frontier_20516_prev_20548, _D_frontier_20516 = _D_frontier_20516, __D_frontier_20516_prev_20548
                    (__D_frontier_20516_prev_20548, __G_L_20522_nonfill_20573, _D_frontier_20516, _D_reached_20517, _G_H_20525, _G_L_20522, _bucket_20536, _condition_20541, _delta_20514, _hi_20540, _lo_20539, _start_20515, D, ) = kernel_8cb1773878c3481f85c6887d83053256(_D_frontier_20516, _G_L_20522, _lo_20539, _hi_20540, D, _G_H_20525, _bucket_20536, _delta_20514, _start_20515, __D_frontier_20516_prev_20548, _D_reached_20517, _count_20538, _condition_20541, __G_L_20522_nonfill_20573, finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1), finch_size(_G_L_20522, 0), finch_size(_G_L_20522, 1), finch_size(__D_frontier_20516_prev_20548, 0), finch_size(__D_frontier_20516_prev_20548, 1), finch_size(_D_reached_20517, 0), finch_size(_D_reached_20517, 1))
                    _count_20538 = glam_release!(_count_20538, glam_args)
                    while _condition_20541[]
                        _condition_20541 = glam_release!(_condition_20541, glam_args)
                        _active_20549 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_frontier_20516_prev_20548, 0), finch_size(__D_frontier_20516_prev_20548, 1), ))
                        _active_result_20574 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_frontier_20516_prev_20548, 0), finch_size(__D_frontier_20516_prev_20548, 1), ))
                        __D_reached_20517_new_20571 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_20516_prev_20548, 0), finch_size(__D_frontier_20516_prev_20548, 1), ))
                        __D_reached_20517_merged_20572 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_20516_prev_20548, 0), finch_size(__D_frontier_20516_prev_20548, 1), ))
                        _count_20538 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_20541 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_20517, glam_args)
                        (__D_frontier_20516_prev_20548, __G_L_20522_nonfill_20573, _D_frontier_20516, _D_reached_20517, _G_H_20525, _G_L_20522, _bucket_20536, _condition_20541, _delta_20514, _hi_20540, _lo_20539, _start_20515, D, ) = kernel_298fdd7289dd4d67839844fe16929f25(__D_frontier_20516_prev_20548, _D_frontier_20516, __G_L_20522_nonfill_20573, _G_L_20522, _D_reached_20517, _lo_20539, _hi_20540, D, _G_H_20525, _bucket_20536, _delta_20514, _start_20515, _active_20549, _active_result_20574, __D_reached_20517_new_20571, __D_reached_20517_merged_20572, _count_20538, _condition_20541, finch_size(__D_frontier_20516_prev_20548, 0), finch_size(__D_frontier_20516_prev_20548, 1), finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1), finch_size(__G_L_20522_nonfill_20573, 1), finch_size(_active_20549, 0), finch_size(_active_20549, 1), finch_size(_active_result_20574, 0), finch_size(_active_result_20574, 1), finch_size(__D_reached_20517_merged_20572, 0), finch_size(__D_reached_20517_merged_20572, 1))
                        __D_reached_20517_new_20571 = glam_release!(__D_reached_20517_new_20571, glam_args)
                        _active_20549 = glam_release!(_active_20549, glam_args)
                        _active_result_20574 = glam_release!(_active_result_20574, glam_args)
                        _count_20538 = glam_release!(_count_20538, glam_args)
                    end
                    _condition_20541 = glam_release!(_condition_20541, glam_args)
                    break
                end
                _condition_20541 = glam_release!(_condition_20541, glam_args)
                _D_frontier_20516 = glam_release!(_D_frontier_20516, glam_args)
                _D_frontier_20516 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_20517 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_20537 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_20542 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __G_H_20525_nonfill_20569 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 1), finch_size(D, 1), ))
                __G_L_20522_nonfill_20563 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_20522, 0), finch_size(_G_L_20522, 1), ))
                (__D_frontier_20516_prev_20550, __D_reached_20517_last_20552, __G_H_20525_nonfill_20569, __G_L_20522_nonfill_20563, _G_H_20525, _G_L_20522, _bucket_20536, _condition_20542, _delta_20514, _start_20515, D, ) = kernel_b6dd01e47db74b0db4d15029c8b08365(D, _lo_20539, _hi_20540, _G_H_20525, _bucket_20536, _start_20515, _delta_20514, _G_L_20522, _D_frontier_20516, _D_reached_20517, _remaining_20537, _condition_20542, __G_H_20525_nonfill_20569, __G_L_20522_nonfill_20563, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_20525, 0), finch_size(_G_H_20525, 1), finch_size(_G_L_20522, 0), finch_size(_G_L_20522, 1), finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1), finch_size(_D_reached_20517, 0), finch_size(_D_reached_20517, 1))
                _hi_20540 = glam_release!(_hi_20540, glam_args)
                _lo_20539 = glam_release!(_lo_20539, glam_args)
                _remaining_20537 = glam_release!(_remaining_20537, glam_args)
                while _condition_20542[]
                    _condition_20542 = glam_release!(_condition_20542, glam_args)
                    _lo_20539 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_20540 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_frontier_20516 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_20538 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_20541 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_20516_prev_20550, __D_reached_20517_last_20552, __G_H_20525_nonfill_20569, __G_L_20522_nonfill_20563, _D_frontier_20516, _G_H_20525, _G_L_20522, _bucket_20536, _condition_20541, _delta_20514, _hi_20540, _lo_20539, _start_20515, D, ) = kernel_450d05e6228c4acb91e711325d2ded48(_start_20515, _bucket_20536, _delta_20514, D, __D_frontier_20516_prev_20550, __D_reached_20517_last_20552, __G_H_20525_nonfill_20569, __G_L_20522_nonfill_20563, _G_H_20525, _G_L_20522, _lo_20539, _hi_20540, _D_frontier_20516, _count_20538, _condition_20541, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1))
                    _count_20538 = glam_release!(_count_20538, glam_args)
                    while _condition_20541[]
                        _condition_20541 = glam_release!(_condition_20541, glam_args)
                        __D_frontier_20516_prev_20548 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1), ))
                        _D_reached_20517 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1), ))
                        _count_20538 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_20541 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __D_frontier_20516_prev_20548, _D_frontier_20516 = _D_frontier_20516, __D_frontier_20516_prev_20548
                        (__D_frontier_20516_prev_20548, __D_frontier_20516_prev_20550, __D_reached_20517_last_20552, __G_H_20525_nonfill_20569, __G_L_20522_nonfill_20563, _D_frontier_20516, _D_reached_20517, _G_H_20525, _G_L_20522, _bucket_20536, _condition_20541, _delta_20514, _hi_20540, _lo_20539, _start_20515, D, ) = kernel_c44ab73895804cd8ba6b13ccd299d865(_D_frontier_20516, _G_L_20522, _lo_20539, _hi_20540, D, __D_frontier_20516_prev_20550, __D_reached_20517_last_20552, __G_H_20525_nonfill_20569, __G_L_20522_nonfill_20563, _G_H_20525, _bucket_20536, _delta_20514, _start_20515, __D_frontier_20516_prev_20548, _D_reached_20517, _count_20538, _condition_20541, finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1), finch_size(_G_L_20522, 1), finch_size(__D_frontier_20516_prev_20548, 0), finch_size(__D_frontier_20516_prev_20548, 1), finch_size(_D_reached_20517, 0), finch_size(_D_reached_20517, 1))
                        _count_20538 = glam_release!(_count_20538, glam_args)
                        while _condition_20541[]
                            _condition_20541 = glam_release!(_condition_20541, glam_args)
                            _active_20549 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_frontier_20516_prev_20548, 0), finch_size(__D_frontier_20516_prev_20548, 1), ))
                            _active_result_20564 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_frontier_20516_prev_20548, 0), finch_size(__D_frontier_20516_prev_20548, 1), ))
                            __D_reached_20517_new_20561 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_20516_prev_20548, 0), finch_size(__D_frontier_20516_prev_20548, 1), ))
                            __D_reached_20517_merged_20562 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_20516_prev_20548, 0), finch_size(__D_frontier_20516_prev_20548, 1), ))
                            _count_20538 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_20541 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(_D_reached_20517, glam_args)
                            (__D_frontier_20516_prev_20548, __D_frontier_20516_prev_20550, __D_reached_20517_last_20552, __G_H_20525_nonfill_20569, __G_L_20522_nonfill_20563, _D_frontier_20516, _D_reached_20517, _G_H_20525, _G_L_20522, _bucket_20536, _condition_20541, _delta_20514, _hi_20540, _lo_20539, _start_20515, D, ) = kernel_8924ad8757e8460699080b3c750384bc(__D_frontier_20516_prev_20548, _D_frontier_20516, __G_L_20522_nonfill_20563, _G_L_20522, _D_reached_20517, _lo_20539, _hi_20540, D, __D_frontier_20516_prev_20550, __D_reached_20517_last_20552, __G_H_20525_nonfill_20569, _G_H_20525, _bucket_20536, _delta_20514, _start_20515, _active_20549, _active_result_20564, __D_reached_20517_new_20561, __D_reached_20517_merged_20562, _count_20538, _condition_20541, finch_size(__D_frontier_20516_prev_20548, 0), finch_size(__D_frontier_20516_prev_20548, 1), finch_size(_D_frontier_20516, 0), finch_size(_D_frontier_20516, 1), finch_size(__G_L_20522_nonfill_20563, 1), finch_size(_active_20549, 0), finch_size(_active_20549, 1), finch_size(_active_result_20564, 0), finch_size(_active_result_20564, 1), finch_size(__D_reached_20517_merged_20562, 0), finch_size(__D_reached_20517_merged_20562, 1))
                            __D_reached_20517_new_20561 = glam_release!(__D_reached_20517_new_20561, glam_args)
                            _active_20549 = glam_release!(_active_20549, glam_args)
                            _active_result_20564 = glam_release!(_active_result_20564, glam_args)
                            _count_20538 = glam_release!(_count_20538, glam_args)
                        end
                        _condition_20541 = glam_release!(_condition_20541, glam_args)
                        break
                    end
                    _condition_20541 = glam_release!(_condition_20541, glam_args)
                    _D_frontier_20516 = glam_release!(_D_frontier_20516, glam_args)
                    _D_frontier_20516 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_20551 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_result_20570 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_reached_20517_new_20567 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_reached_20517_merged_20568 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _remaining_20537 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_20542 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(__D_reached_20517_last_20552, glam_args)
                    (__D_frontier_20516_prev_20550, __D_reached_20517_last_20552, __G_H_20525_nonfill_20569, __G_L_20522_nonfill_20563, _G_H_20525, _G_L_20522, _bucket_20536, _condition_20542, _delta_20514, _start_20515, D, ) = kernel_5b2dc285b4964fd8acc03e7766b0e430(D, _lo_20539, _hi_20540, __D_frontier_20516_prev_20550, __G_H_20525_nonfill_20569, _G_H_20525, __D_reached_20517_last_20552, _bucket_20536, _start_20515, _delta_20514, __G_L_20522_nonfill_20563, _G_L_20522, _D_frontier_20516, _active_20551, _active_result_20570, __D_reached_20517_new_20567, __D_reached_20517_merged_20568, _remaining_20537, _condition_20542, finch_size(D, 0), finch_size(D, 1), finch_size(__D_frontier_20516_prev_20550, 0), finch_size(__D_frontier_20516_prev_20550, 1), finch_size(__G_H_20525_nonfill_20569, 1), finch_size(_D_frontier_20516, 1), finch_size(_active_20551, 0), finch_size(_active_20551, 1), finch_size(_active_result_20570, 0), finch_size(_active_result_20570, 1), finch_size(__D_reached_20517_merged_20568, 0), finch_size(__D_reached_20517_merged_20568, 1))
                    __D_reached_20517_new_20567 = glam_release!(__D_reached_20517_new_20567, glam_args)
                    _D_frontier_20516 = glam_release!(_D_frontier_20516, glam_args)
                    _active_20551 = glam_release!(_active_20551, glam_args)
                    _active_result_20570 = glam_release!(_active_result_20570, glam_args)
                    _hi_20540 = glam_release!(_hi_20540, glam_args)
                    _lo_20539 = glam_release!(_lo_20539, glam_args)
                    _remaining_20537 = glam_release!(_remaining_20537, glam_args)
                end
                _condition_20542 = glam_release!(_condition_20542, glam_args)
                break
            end
            _condition_20542 = glam_release!(_condition_20542, glam_args)
            _G_H_20525 = glam_release!(_G_H_20525, glam_args)
            _G_L_20522 = glam_release!(_G_L_20522, glam_args)
            _bucket_20536 = glam_release!(_bucket_20536, glam_args)
            _delta_20514 = glam_release!(_delta_20514, glam_args)
            _start_20515 = glam_release!(_start_20515, glam_args)
        end
    else
        _condition_20545 = glam_release!(_condition_20545, glam_args)
        _changed_20608 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_20608, D, G, ) = kernel_a70b151a48f94f9eb0bb99db9e7a3bd5(D, G, _changed_20608)
        while _changed_20608[]
            _changed_20608 = glam_release!(_changed_20608, glam_args)
            _D_prev_20553 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            (_D_prev_20553, D, D_new, G, ) = kernel_0a56d3f3ab884811ab705d566cca6c7c(D, G, _D_prev_20553, D_new, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _G_T_20588 = glam_transpose(G, (1, 0,))
            _G_stored_20591 = glam_dimension_size(G, 1)
            __G_T_20588_stored_20590 = glam_dimension_size(_G_T_20588, 1)
            _changed_20595 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_20588_stored_20590, _D_prev_20553, _G_T_20588, _G_stored_20591, _changed_20595, D, D_new, G, ) = kernel_56af31d375f64544b77784c06d3e6ffe(__G_T_20588_stored_20590, _D_prev_20553, _G_T_20588, _G_stored_20591, D, D_new, G, _changed_20595)
            while _changed_20595[]
                _changed_20595 = glam_release!(_changed_20595, glam_args)
                __D_prev_20553_prev_20596 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_20553, 0), finch_size(_D_prev_20553, 1), ))
                _D_new_prev_20604 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D_new, 0), finch_size(D_new, 1), ))
                _active_20554 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_prev_20553, 0), finch_size(_D_prev_20553, 1), ))
                (__D_prev_20553_prev_20596, __G_T_20588_stored_20590, _D_new_prev_20604, _D_prev_20553, _G_T_20588, _G_stored_20591, _active_20554, D, G, ) = kernel_b07023c84b304e68adbccdab84f0dfed(_D_prev_20553, D_new, D, __G_T_20588_stored_20590, _G_T_20588, _G_stored_20591, G, __D_prev_20553_prev_20596, _D_new_prev_20604, _active_20554, finch_size(_D_prev_20553, 0), finch_size(_D_prev_20553, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_active_20554, 0), finch_size(_active_20554, 1))
                D_new = glam_release!(D_new, glam_args)
                __active_20554_stored_20589 = glam_dimension_size(_active_20554, 1)
                _push_pull_cost_20592 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_20593 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_20594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_prev_20553_prev_20596, __G_T_20588_stored_20590, _D_new_prev_20604, _D_prev_20553, _G_T_20588, _G_stored_20591, _active_20554, _push_pull_condition_20594, D, G, ) = kernel_a6f65fd901cd44ca9dc1541193042495(_active_20554, _G_T_20588, __active_20554_stored_20589, __G_T_20588_stored_20590, G, _G_stored_20591, __D_prev_20553_prev_20596, _D_new_prev_20604, _D_prev_20553, D, _push_pull_cost_20592, _push_pull_cost_20593, _push_pull_condition_20594)
                __active_20554_stored_20589 = glam_release!(__active_20554_stored_20589, glam_args)
                _push_pull_cost_20592 = glam_release!(_push_pull_cost_20592, glam_args)
                _push_pull_cost_20593 = glam_release!(_push_pull_cost_20593, glam_args)
                if _push_pull_condition_20594[]
                    _push_pull_condition_20594 = glam_release!(_push_pull_condition_20594, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_20554, 0), finch_size(_G_T_20588, 0), ))
                    _short_circuit_21770 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_prev_20553_prev_20596, __G_T_20588_stored_20590, _D_new_prev_20604, _D_prev_20553, _G_T_20588, _G_stored_20591, D, D_new, G, ) = kernel_1e03114db22345998ae1a343f0705649(_active_20554, _G_T_20588, __D_prev_20553_prev_20596, __G_T_20588_stored_20590, _D_new_prev_20604, _D_prev_20553, _G_stored_20591, D, G, D_new, _short_circuit_21770, finch_size(_active_20554, 0), finch_size(_active_20554, 1), finch_size(_G_T_20588, 0))
                    _active_20554 = glam_release!(_active_20554, glam_args)
                    _short_circuit_21770 = glam_release!(_short_circuit_21770, glam_args)
                else
                    _push_pull_condition_20594 = glam_release!(_push_pull_condition_20594, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_20554, 0), finch_size(G, 1), ))
                    (__D_prev_20553_prev_20596, __G_T_20588_stored_20590, _D_new_prev_20604, _D_prev_20553, _G_T_20588, _G_stored_20591, D, D_new, G, ) = kernel_85ad11b87aca4e95954b7957c1fd0c61(_active_20554, G, __D_prev_20553_prev_20596, __G_T_20588_stored_20590, _D_new_prev_20604, _D_prev_20553, _G_T_20588, _G_stored_20591, D, D_new, finch_size(_active_20554, 0), finch_size(_active_20554, 1), finch_size(G, 1))
                    _active_20554 = glam_release!(_active_20554, glam_args)
                end
                __D_prev_20553_changed_20599 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_changed_20603 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_new_changed_20607 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_20595 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_20588_stored_20590, _D_prev_20553, _G_T_20588, _G_stored_20591, _changed_20595, D, D_new, G, ) = kernel_c1131ae5544842c68cde436d4f84b935(D, D_new, _D_prev_20553, __D_prev_20553_prev_20596, _D_new_prev_20604, __G_T_20588_stored_20590, _G_T_20588, _G_stored_20591, G, __D_prev_20553_changed_20599, _D_changed_20603, _D_new_changed_20607, _changed_20595, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_20553, 0), finch_size(_D_prev_20553, 1))
                __D_prev_20553_changed_20599 = glam_release!(__D_prev_20553_changed_20599, glam_args)
                __D_prev_20553_prev_20596 = glam_release!(__D_prev_20553_prev_20596, glam_args)
                _D_changed_20603 = glam_release!(_D_changed_20603, glam_args)
                _D_new_changed_20607 = glam_release!(_D_new_changed_20607, glam_args)
                _D_new_prev_20604 = glam_release!(_D_new_prev_20604, glam_args)
            end
            _changed_20595 = glam_release!(_changed_20595, glam_args)
            break
        end
        _changed_20608 = glam_release!(_changed_20608, glam_args)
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
