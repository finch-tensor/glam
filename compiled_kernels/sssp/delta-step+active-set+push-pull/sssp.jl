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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16640 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#16640, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_945eb76e515646e6917034b19f426cc2(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#16670 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16671 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#16671, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_4e7dd4e0eb844778b483cac15d99c806(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#16654 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16669 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#16669, #delta#16642, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_0eb95c175ab3440abf5669fd7959a308(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v2 .= 0.0
        v2[] <<Finch.initwrite(0.0)>>= 2.0
        v3 .= Inf
        for v9 = 1:v6
            v3[] <<min>>= v0[v9]
        end
        v4 .= true
        for v10 = 1:v7
            for v11 = 1:v8
                v4[] &= Finch.or(isequal(v1[v11,v10],Inf),!((v2[] <= v1[v11,v10])))
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v2,v3,v0,v1
    end
end)

# block kernel 3
# arguments: #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16655 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16656 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#16655, #condition#16661, #delta#16642, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_56a55293a58a4299ba6ab328507cda1e(v0,v1,v2,v3,v4,v5,v6)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16702_stored#16704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16655 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#16683 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#16702_stored#16704, #G_T#16702, #G_nonfill#16683, #G_stored#16705, #bucket#16655, #condition#16661, #delta#16642, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_1e9c71295b234beb95e5ca4eb66916a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= false
        for v17 = 1:v10
            for v18 = 1:v11
                if !isequal(!isequal(v0[v18,v17],Inf),false)
                    v9[v18,v17] <<Finch.initwrite(false)>>= !isequal(v0[v18,v17],Inf)
                end
            end
        end
        return v1,v2,v9,v3,v4,v5,v6,v7,v8,v0
    end
end)

# block kernel 5
# arguments: #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16655 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16702_stored#16704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16709_stored#16712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#16683 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#16705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16657 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16702_stored#16704, ##G_T#16709_stored#16712, #D_frontier#16644, #G_T#16702, #G_nonfill#16683, #G_stored#16705, #bucket#16655, #condition#16660, #delta#16642, #hi#16659, #lo#16658, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_9ce9cdaf9b8c4509aa0482a5cc6a8259(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        for v23 = 1:v15
            if !isequal(ifelse(Finch.and((v3[v23] >= v10[]),(v3[v23] < v11[])),v3[v23],Inf),Inf)
                v12[v23] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v23] >= v10[]),(v3[v23] < v11[])),v3[v23],Inf)
            end
        end
        v13 .= 0
        for v24 = 1:v22
            v13[] += !isequal(v12[v24],Inf)
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v5,v12,v6,v7,v8,v1,v14,v2,v11,v10,v0,v3,v9
    end
end)

# block kernel 6
# arguments: #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#16702_stored#16704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16709_stored#16712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#16683 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#16705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16655 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#16644_prev#16672 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#16644_prev#16672, ##G_T#16702_stored#16704, ##G_T#16709_stored#16712, #D_frontier#16644, #G_T#16702, #G_nonfill#16683, #G_stored#16705, #bucket#16655, #delta#16642, #hi#16659, #lo#16658, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_a8c5c5ed088d488199fc718e77168898(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v23 = 1:v14
            if !isequal(v0[v23],Inf)
                v13[v23] <<Finch.initwrite(Inf)>>= v0[v23]
            end
        end
        return v13,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 7
# arguments: #G_T#16702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#16644_stored#16703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16702_stored#16704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#16644_prev#16672 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#16709_stored#16712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#16683 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#16655 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#16706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#16707 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#16708 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#16644_prev#16672, ##G_T#16702_stored#16704, ##G_T#16709_stored#16712, #D_frontier#16644, #G_T#16702, #G_nonfill#16683, #G_stored#16705, #bucket#16655, #delta#16642, #hi#16659, #lo#16658, #push_pull_condition#16708, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_971f7d8b27a442069742014aabe828d8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v15[] <= v16[])
        return v5,v2,v6,v7,v0,v8,v4,v9,v10,v11,v12,v17,v13,v14,v3
    end
end)

# block kernel 8
# arguments: #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#16702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#16644_prev#16672 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#16702_stored#16704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16709_stored#16712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#16683 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#16705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16655 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16645 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#17029 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#16644_prev#16672, ##G_T#16702_stored#16704, ##G_T#16709_stored#16712, #D_reached#16645, #G_T#16702, #G_nonfill#16683, #G_stored#16705, #bucket#16655, #delta#16642, #hi#16659, #lo#16658, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.ShortCircuitScalar{Inf, Float64}()
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_9964abb2467c4a769ead6c8e446d089c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        for v26 = 1:v17
            v15 .= Inf
            for v27 = 1:v16
                v15[] <<min>>= (v0[Finch.follow(v27)] + v1[v27,v26])
            end
            if !isequal(v15[],Inf)
                v14[v26] <<min>>= v15[]
            end
        end
        return v2,v3,v4,v14,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 9
# arguments: #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#16644_prev#16672 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#16702_stored#16704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16709_stored#16712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#16683 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#16705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16655 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16645 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#16644_prev#16672, ##G_T#16702_stored#16704, ##G_T#16709_stored#16712, #D_reached#16645, #G_T#16702, #G_nonfill#16683, #G_stored#16705, #bucket#16655, #delta#16642, #hi#16659, #lo#16658, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_11f5048a7d2747e1b45b5fad1b173a1c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= Inf
        for v25 = 1:v15
            if !isequal(v0[v25],Inf)
                for v26 = 1:v17
                    if !isequal((v0[v25] + v1[v26,v25]),Inf)
                        v14[v26] <<min>>= (v0[v25] + v1[v26,v25])
                    end
                end
            end
        end
        return v2,v3,v4,v14,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1
    end
end)

# block kernel 10
# arguments: #D_reached#16645 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#16644_prev#16672 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#16702_stored#16704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16709_stored#16712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#16683 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#16705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16655 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16657 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#16644_prev#16672, ##G_T#16702_stored#16704, ##G_T#16709_stored#16712, #D_frontier#16644, #D_reached#16645, #G_T#16702, #G_nonfill#16683, #G_stored#16705, #bucket#16655, #condition#16660, #delta#16642, #hi#16659, #lo#16658, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_7414a4a99e754a82b21898fa3f74e6ce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v26)
        v14 .= Inf
        for v27 = 1:v17
            if !isequal(ifelse(Finch.and(Finch.and((v0[v27] >= v1[]),(v0[v27] < v2[])),!isequal(min(v0[v27],v3[v27]),v3[v27])),v0[v27],Inf),Inf)
                v14[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v27] >= v1[]),(v0[v27] < v2[])),!isequal(min(v0[v27],v3[v27]),v3[v27])),v0[v27],Inf)
            end
        end
        for v28 = 1:v17
            v3[v28] <<min>>= v0[v28]
        end
        v15 .= 0
        for v29 = 1:v26
            v15[] += !isequal(v14[v29],Inf)
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v4,v5,v6,v14,v0,v7,v8,v9,v10,v16,v11,v2,v1,v12,v3,v13
    end
end)

# block kernel 11
# arguments: ##D_frontier#16644_prev#16672 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#16683 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#16702_stored#16704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16709_stored#16712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#16645 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#16702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16655 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#16684 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_frontier#16644_prev#16672, ##G_T#16702_stored#16704, ##G_T#16709_stored#16712, #D_frontier#16644, #D_reached#16645, #G_T#16702, #G_nonfill#16683, #G_stored#16705, #active_result#16684, #bucket#16655, #delta#16642, #hi#16659, #lo#16658, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v20 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_26e4774d55e243e4bd03af0ae8abbcf8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v27)
        v15 .= false
        for v29 = 1:v17
            if !isequal(!isequal(v0[v29],v1[v29]),false)
                v15[v29] <<Finch.initwrite(false)>>= !isequal(v0[v29],v1[v29])
            end
        end
        for v30 = 1:v27
            if v15[v30]
                v0[v30] := v1[v30]
            end
        end
        v16 .= false
        for v31 = 1:v27
            if !isequal(v15[v31],false)
                for v32 = 1:v20
                    if !isequal(Finch.and(v15[v31],v2[v32,v31]),false)
                        v16[v32] |= Finch.and(v15[v31],v2[v32,v31])
                    end
                end
            end
        end
        return v0,v3,v4,v1,v5,v6,v2,v7,v16,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 12
# arguments: ##active_result#16684_stored#16710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#16644_stored#16711 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16709_stored#16712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#16644_prev#16672 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#16702_stored#16704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#16645 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#16683 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#16684 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#16655 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#16714 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#16715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#16716 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#16644_prev#16672, ##G_T#16702_stored#16704, ##G_T#16709_stored#16712, #D_frontier#16644, #D_reached#16645, #G_T#16702, #G_nonfill#16683, #G_stored#16705, #active_result#16684, #bucket#16655, #delta#16642, #hi#16659, #lo#16658, #push_pull_condition#16716, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9131c1363c7c44ffaa4eec38f508b929(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v0[],v5[]),1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v7,v3,v8,v9,v1,v10,v5,v11,v12,v13,v14,v15,v20,v16,v17,v4
    end
end)

# block kernel 13
# arguments: #active_result#16684 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#16702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#16644_prev#16672 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#16702_stored#16704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16709_stored#16712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#16645 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#16683 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#16705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16655 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#16645_new#16681 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#17266 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#16644_prev#16672, ##D_reached#16645_new#16681, ##G_T#16702_stored#16704, ##G_T#16709_stored#16712, #D_reached#16645, #G_T#16702, #G_nonfill#16683, #G_stored#16705, #active_result#16684, #bucket#16655, #delta#16642, #hi#16659, #lo#16658, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
    Finch.@finch_kernel function kernel_afd36d62acec446995408adc017edb5e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= Inf
        for v30 = 1:v18
            if !isequal(v0[v30],false)
                v17 .= Inf
                for v31 = 1:v19
                    v17[] <<min>>= (ifelse(v0[v30],0,Inf) + v1[Finch.follow(v31)] + v2[v31,v30])
                end
                if !isequal(v17[],Inf)
                    v16[v30] <<min>>= v17[]
                end
            end
        end
        return v3,v16,v4,v5,v6,v2,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 14
# arguments: #active_result#16684 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#16644_prev#16672 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#16702_stored#16704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16709_stored#16712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#16645 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#16702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#16683 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#16705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16655 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#16645_new#16681 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#16644_prev#16672, ##D_reached#16645_new#16681, ##G_T#16702_stored#16704, ##G_T#16709_stored#16712, #D_reached#16645, #G_T#16702, #G_nonfill#16683, #G_stored#16705, #active_result#16684, #bucket#16655, #delta#16642, #hi#16659, #lo#16658, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_1c78fd7aea754f1e85bbf3b3e6e50e63(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v29 = 1:v18
            if !isequal(v1[v29],Inf)
                for v30 = 1:v17
                    if !isequal((ifelse(v0[Finch.follow(v30)],0,Inf) + v1[v29] + v2[v30,v29]),Inf)
                        v16[v30] <<min>>= (ifelse(v0[Finch.follow(v30)],0,Inf) + v1[v29] + v2[v30,v29])
                    end
                end
            end
        end
        return v3,v16,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v2
    end
end)

# block kernel 15
# arguments: #active_result#16684 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#16645_new#16681 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#16645 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#16644_prev#16672 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#16702_stored#16704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16709_stored#16712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#16683 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#16705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16655 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#16645_merged#16682 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16657 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#16644_prev#16672, ##G_T#16702_stored#16704, ##G_T#16709_stored#16712, #D_frontier#16644, #D_reached#16645, #G_T#16702, #G_nonfill#16683, #G_stored#16705, #bucket#16655, #condition#16660, #delta#16642, #hi#16659, #lo#16658, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v31 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_fff84e68bee149efb7aac4f5e5e26918(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31,v32)
        v16 .= Inf
        for v33 = 1:v20
            if !isequal(ifelse(v0[v33],v1[v33],v2[v33]),Inf)
                v16[v33] <<Finch.initwrite(Inf)>>= ifelse(v0[v33],v1[v33],v2[v33])
            end
        end
        v17 .= Inf
        for v34 = 1:v31
            if !isequal(ifelse(Finch.and(Finch.and((v16[v34] >= v3[]),(v16[v34] < v4[])),!isequal(min(v16[v34],v5[v34]),v5[v34])),v16[v34],Inf),Inf)
                v17[v34] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v16[v34] >= v3[]),(v16[v34] < v4[])),!isequal(min(v16[v34],v5[v34]),v5[v34])),v16[v34],Inf)
            end
        end
        for v35 = 1:v31
            v5[v35] <<min>>= v16[v35]
        end
        v18 .= 0
        for v36 = 1:v32
            v18[] += !isequal(v17[v36],Inf)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v6,v7,v8,v17,v16,v9,v10,v11,v12,v19,v13,v4,v3,v14,v5,v15
    end
end)

# block kernel 16
# arguments: #bucket#16655 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16702_stored#16704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16709_stored#16712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16702 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#16683 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#16705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#16656 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16661 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16702_stored#16704, ##G_T#16709_stored#16712, #G_T#16702, #G_nonfill#16683, #G_stored#16705, #bucket#16655, #condition#16661, #delta#16642, #start#16643, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
    Finch.@finch_kernel function kernel_0ca5458181944dbfb1a63195db798997(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v0[] += 1
        v10 .= 0
        for v19 = 1:v12
            v10[] += Finch.and((v1[v19] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v19],Inf))
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v4,v5,v6,v7,v8,v0,v11,v3,v2,v1,v9
    end
end)

# block kernel 17
# arguments: #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#16651 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16662 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16663 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16668 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#16651, #G_L#16648, #bucket#16662, #condition#16668, #delta#16642, #start#16643, D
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
    Finch.@finch_kernel function kernel_93ed271daaf1428096dbc8d7e76e8c77(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 18
# arguments: #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16662 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16651 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16666 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16664 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16667 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#16644, #G_H#16651, #G_L#16648, #bucket#16662, #condition#16667, #delta#16642, #hi#16666, #lo#16665, #start#16643, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_fbaf0fda70c34df0baaec2ddd4f95485(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v17 = 1:v11
            if !isequal(ifelse(Finch.and((v3[v17] >= v6[]),(v3[v17] < v7[])),v3[v17],Inf),Inf)
                v8[v17] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v17] >= v6[]),(v3[v17] < v7[])),v3[v17],Inf)
            end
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

# block kernel 19
# arguments: #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#16648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16666 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16651 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16662 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#16644_prev#16674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#16645 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16664 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16667 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#16648_nonfill#16697 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#16644_prev#16674, ##G_L#16648_nonfill#16697, #D_frontier#16644, #D_reached#16645, #G_H#16651, #G_L#16648, #bucket#16662, #condition#16667, #delta#16642, #hi#16666, #lo#16665, #start#16643, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v16 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_7bc6fa6fcea64bc994a812064196196d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v20,v21)
        v10 .= Inf
        for v24 = 1:v20
            if !isequal(v9[v24],Inf)
                for v25 = 1:v16
                    if !isequal((v9[v24] + v1[v25,v24]),Inf)
                        v10[v25] <<min>>= (v9[v24] + v1[v25,v24])
                    end
                end
            end
        end
        v0 .= Inf
        for v26 = 1:v21
            if !isequal(ifelse(Finch.and(Finch.and((v10[v26] >= v2[]),(v10[v26] < v3[])),!isequal(min(v10[v26],v4[v26]),v4[v26])),v10[v26],Inf),Inf)
                v0[v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v10[v26] >= v2[]),(v10[v26] < v3[])),!isequal(min(v10[v26],v4[v26]),v4[v26])),v10[v26],Inf)
            end
        end
        for v27 = 1:v21
            v4[v27] <<min>>= v10[v27]
        end
        v11 .= 0
        for v28 = 1:v14
            v11[] += !isequal(v0[v28],Inf)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        v13 .= false
        for v29 = 1:v15
            for v30 = 1:v16
                if !isequal(!isequal(v1[v30,v29],Inf),false)
                    v13[v30,v29] <<Finch.initwrite(false)>>= !isequal(v1[v30,v29],Inf)
                end
            end
        end
        return v9,v13,v0,v10,v5,v1,v6,v12,v7,v3,v2,v8,v4
    end
end)

# block kernel 20
# arguments: ##D_frontier#16644_prev#16674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#16648_nonfill#16697 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#16648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16645 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16666 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16651 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16662 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16675 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#16698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#16645_new#16695 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#16645_merged#16696 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16664 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16667 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#16644_prev#16674, ##G_L#16648_nonfill#16697, #D_frontier#16644, #D_reached#16645, #G_H#16651, #G_L#16648, #bucket#16662, #condition#16667, #delta#16642, #hi#16666, #lo#16665, #start#16643, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v21 = 1
        v28 = 1
        v29 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_5ce127fe0d254934b820e7fec6266e8e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v28,v29,v31)
        v12 .= false
        for v32 = 1:v18
            if !isequal(!isequal(v0[v32],v1[v32]),false)
                v12[v32] <<Finch.initwrite(false)>>= !isequal(v0[v32],v1[v32])
            end
        end
        for v33 = 1:v28
            if v12[v33]
                v0[v33] := v1[v33]
            end
        end
        v13 .= false
        for v34 = 1:v28
            if !isequal(v12[v34],false)
                for v35 = 1:v21
                    if !isequal(Finch.and(v12[v34],v2[v35,v34]),false)
                        v13[v35] |= Finch.and(v12[v34],v2[v35,v34])
                    end
                end
            end
        end
        v14 .= Inf
        for v36 = 1:v19
            if !isequal(v1[v36],Inf)
                for v37 = 1:v29
                    if !isequal((ifelse(v13[Finch.follow(v37)],0,Inf) + v1[v36] + v3[v37,v36]),Inf)
                        v14[v37] <<min>>= (ifelse(v13[Finch.follow(v37)],0,Inf) + v1[v36] + v3[v37,v36])
                    end
                end
            end
        end
        v15 .= Inf
        for v38 = 1:v29
            if !isequal(ifelse(v13[v38],v14[v38],v4[v38]),Inf)
                v15[v38] <<Finch.initwrite(Inf)>>= ifelse(v13[v38],v14[v38],v4[v38])
            end
        end
        v1 .= Inf
        for v39 = 1:v31
            if !isequal(ifelse(Finch.and(Finch.and((v15[v39] >= v5[]),(v15[v39] < v6[])),!isequal(min(v15[v39],v7[v39]),v7[v39])),v15[v39],Inf),Inf)
                v1[v39] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v15[v39] >= v5[]),(v15[v39] < v6[])),!isequal(min(v15[v39],v7[v39]),v7[v39])),v15[v39],Inf)
            end
        end
        for v40 = 1:v31
            v7[v40] <<min>>= v15[v40]
        end
        v16 .= 0
        for v41 = 1:v19
            v16[] += !isequal(v1[v41],Inf)
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v0,v2,v1,v15,v8,v3,v9,v17,v10,v6,v5,v11,v7
    end
end)

# block kernel 21
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16666 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#16651 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16662 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#16648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#16645 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#16663 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16668 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_H#16651_nonfill#16693 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#16648_nonfill#16688 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#16644_prev#16676, ##D_reached#16645_last#16678, ##G_H#16651_nonfill#16693, ##G_L#16648_nonfill#16688, #G_H#16651, #G_L#16648, #bucket#16662, #condition#16668, #delta#16642, #start#16643, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_0a111f35cc8c48c89086f85601c4cba4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v8 .= Inf
        for v25 = 1:v14
            if !isequal(ifelse(Finch.and((v0[v25] >= v1[]),(v0[v25] < v2[])),v0[v25],Inf),Inf)
                v8[v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v25] >= v1[]),(v0[v25] < v2[])),v0[v25],Inf)
            end
        end
        v9 .= Inf
        for v26 = 1:v19
            if !isequal(v8[v26],Inf)
                for v27 = 1:v16
                    if !isequal((v8[v26] + v3[v27,v26]),Inf)
                        v9[v27] <<min>>= (v8[v26] + v3[v27,v26])
                    end
                end
            end
        end
        for v28 = 1:v20
            v0[v28] <<min>>= v9[v28]
        end
        v4[] += 1
        v10 .= 0
        for v29 = 1:v14
            v10[] += Finch.and((v0[v29] >= (v5[] + (v4[] * v6[]))),!isequal(v0[v29],Inf))
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        v12 .= false
        for v30 = 1:v15
            for v31 = 1:v16
                if !isequal(!isequal(v3[v31,v30],Inf),false)
                    v12[v31,v30] <<Finch.initwrite(false)>>= !isequal(v3[v31,v30],Inf)
                end
            end
        end
        v13 .= false
        for v32 = 1:v17
            for v33 = 1:v18
                if !isequal(!isequal(v7[v33,v32],Inf),false)
                    v13[v33,v32] <<Finch.initwrite(false)>>= !isequal(v7[v33,v32],Inf)
                end
            end
        end
        return v8,v9,v12,v13,v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 22
# arguments: #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16662 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#16644_prev#16676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#16645_last#16678 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#16651_nonfill#16693 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#16648_nonfill#16688 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#16651 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16666 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16664 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16667 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#16644_prev#16676, ##D_reached#16645_last#16678, ##G_H#16651_nonfill#16693, ##G_L#16648_nonfill#16688, #D_frontier#16644, #G_H#16651, #G_L#16648, #bucket#16662, #condition#16667, #delta#16642, #hi#16666, #lo#16665, #start#16643, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_68a6cca96a5b44ae8fd66000d41eff61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        for v27 = 1:v15
            if !isequal(ifelse(Finch.and((v3[v27] >= v10[]),(v3[v27] < v11[])),v3[v27],Inf),Inf)
                v12[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v27] >= v10[]),(v3[v27] < v11[])),v3[v27],Inf)
            end
        end
        v13 .= 0
        for v28 = 1:v26
            v13[] += !isequal(v12[v28],Inf)
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v4,v5,v6,v7,v12,v8,v9,v1,v14,v2,v11,v10,v0,v3
    end
end)

# block kernel 23
# arguments: #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#16648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16666 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#16644_prev#16676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#16645_last#16678 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#16651_nonfill#16693 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#16648_nonfill#16688 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#16651 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16662 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#16644_prev#16674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#16645 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16664 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16667 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#16644_prev#16674, ##D_frontier#16644_prev#16676, ##D_reached#16645_last#16678, ##G_H#16651_nonfill#16693, ##G_L#16648_nonfill#16688, #D_frontier#16644, #D_reached#16645, #G_H#16651, #G_L#16648, #bucket#16662, #condition#16667, #delta#16642, #hi#16666, #lo#16665, #start#16643, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v19 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_d7bdfec476f746a38700419999ffc197(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v29,v30)
        v14 .= Inf
        for v31 = 1:v29
            if !isequal(v13[v31],Inf)
                for v32 = 1:v19
                    if !isequal((v13[v31] + v1[v32,v31]),Inf)
                        v14[v32] <<min>>= (v13[v31] + v1[v32,v31])
                    end
                end
            end
        end
        v0 .= Inf
        for v33 = 1:v30
            if !isequal(ifelse(Finch.and(Finch.and((v14[v33] >= v2[]),(v14[v33] < v3[])),!isequal(min(v14[v33],v4[v33]),v4[v33])),v14[v33],Inf),Inf)
                v0[v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v14[v33] >= v2[]),(v14[v33] < v3[])),!isequal(min(v14[v33],v4[v33]),v4[v33])),v14[v33],Inf)
            end
        end
        for v34 = 1:v30
            v4[v34] <<min>>= v14[v34]
        end
        v15 .= 0
        for v35 = 1:v17
            v15[] += !isequal(v0[v35],Inf)
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v13,v5,v6,v7,v8,v0,v14,v9,v1,v10,v16,v11,v3,v2,v12,v4
    end
end)

# block kernel 24
# arguments: ##D_frontier#16644_prev#16674 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#16648_nonfill#16688 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#16648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16645 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16666 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#16644_prev#16676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#16645_last#16678 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#16651_nonfill#16693 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#16651 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16662 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16675 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#16689 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#16645_new#16686 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#16645_merged#16687 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16664 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16667 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#16644_prev#16674, ##D_frontier#16644_prev#16676, ##D_reached#16645_last#16678, ##G_H#16651_nonfill#16693, ##G_L#16648_nonfill#16688, #D_frontier#16644, #D_reached#16645, #G_H#16651, #G_L#16648, #bucket#16662, #condition#16667, #delta#16642, #hi#16666, #lo#16665, #start#16643, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = 1
        v22 = 1
        v24 = 1
        v35 = 1
        v36 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_cb8ec4fd90f446e49d568264df8f5ab6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v35,v36,v38)
        v15 .= false
        for v39 = 1:v21
            if !isequal(!isequal(v0[v39],v1[v39]),false)
                v15[v39] <<Finch.initwrite(false)>>= !isequal(v0[v39],v1[v39])
            end
        end
        for v40 = 1:v35
            if v15[v40]
                v0[v40] := v1[v40]
            end
        end
        v16 .= false
        for v41 = 1:v35
            if !isequal(v15[v41],false)
                for v42 = 1:v24
                    if !isequal(Finch.and(v15[v41],v2[v42,v41]),false)
                        v16[v42] |= Finch.and(v15[v41],v2[v42,v41])
                    end
                end
            end
        end
        v17 .= Inf
        for v43 = 1:v22
            if !isequal(v1[v43],Inf)
                for v44 = 1:v36
                    if !isequal((ifelse(v16[Finch.follow(v44)],0,Inf) + v1[v43] + v3[v44,v43]),Inf)
                        v17[v44] <<min>>= (ifelse(v16[Finch.follow(v44)],0,Inf) + v1[v43] + v3[v44,v43])
                    end
                end
            end
        end
        v18 .= Inf
        for v45 = 1:v36
            if !isequal(ifelse(v16[v45],v17[v45],v4[v45]),Inf)
                v18[v45] <<Finch.initwrite(Inf)>>= ifelse(v16[v45],v17[v45],v4[v45])
            end
        end
        v1 .= Inf
        for v46 = 1:v38
            if !isequal(ifelse(Finch.and(Finch.and((v18[v46] >= v5[]),(v18[v46] < v6[])),!isequal(min(v18[v46],v7[v46]),v7[v46])),v18[v46],Inf),Inf)
                v1[v46] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v18[v46] >= v5[]),(v18[v46] < v6[])),!isequal(min(v18[v46],v7[v46]),v7[v46])),v18[v46],Inf)
            end
        end
        for v47 = 1:v38
            v7[v47] <<min>>= v18[v47]
        end
        v19 .= 0
        for v48 = 1:v22
            v19[] += !isequal(v1[v48],Inf)
        end
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v19[] > 0)
        return v0,v8,v9,v10,v2,v1,v18,v11,v3,v12,v20,v13,v6,v5,v14,v7
    end
end)

# block kernel 25
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16666 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#16644_prev#16676 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#16651_nonfill#16693 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#16651 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#16645_last#16678 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#16662 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16643 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#16648_nonfill#16688 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#16648 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#16644 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#16677 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#16694 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#16645_new#16691 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#16645_merged#16692 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#16663 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16668 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#16644_prev#16676, ##D_reached#16645_last#16678, ##G_H#16651_nonfill#16693, ##G_L#16648_nonfill#16688, #G_H#16651, #G_L#16648, #bucket#16662, #condition#16668, #delta#16642, #start#16643, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v22 = 1
        v30 = 1
        v31 = 1
        v32 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_3cce3f9bef6f44a1bbb7410339eb81be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v30,v31,v32,v34)
        v12 .= Inf
        for v35 = 1:v19
            if !isequal(ifelse(Finch.and((v0[v35] >= v1[]),(v0[v35] < v2[])),v0[v35],Inf),Inf)
                v12[v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v35] >= v1[]),(v0[v35] < v2[])),v0[v35],Inf)
            end
        end
        v13 .= false
        for v36 = 1:v20
            if !isequal(!isequal(v3[v36],v12[v36]),false)
                v13[v36] <<Finch.initwrite(false)>>= !isequal(v3[v36],v12[v36])
            end
        end
        for v37 = 1:v31
            if v13[v37]
                v3[v37] := v12[v37]
            end
        end
        v14 .= false
        for v38 = 1:v31
            if !isequal(v13[v38],false)
                for v39 = 1:v22
                    if !isequal(Finch.and(v13[v38],v4[v39,v38]),false)
                        v14[v39] |= Finch.and(v13[v38],v4[v39,v38])
                    end
                end
            end
        end
        v15 .= Inf
        for v40 = 1:v30
            if !isequal(v12[v40],Inf)
                for v41 = 1:v32
                    if !isequal((ifelse(v14[Finch.follow(v41)],0,Inf) + v12[v40] + v5[v41,v40]),Inf)
                        v15[v41] <<min>>= (ifelse(v14[Finch.follow(v41)],0,Inf) + v12[v40] + v5[v41,v40])
                    end
                end
            end
        end
        v16 .= Inf
        for v42 = 1:v32
            if !isequal(ifelse(v14[v42],v15[v42],v6[v42]),Inf)
                v16[v42] <<Finch.initwrite(Inf)>>= ifelse(v14[v42],v15[v42],v6[v42])
            end
        end
        for v43 = 1:v34
            v0[v43] <<min>>= v16[v43]
        end
        v7[] += 1
        v17 .= 0
        for v44 = 1:v19
            v17[] += Finch.and((v0[v44] >= (v8[] + (v7[] * v9[]))),!isequal(v0[v44],Inf))
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v3,v16,v4,v10,v5,v11,v7,v18,v9,v8,v0
    end
end)

# block kernel 26
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16734 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#16734, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3250bd584b3d44aeaea12e01e599c1c7(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 27
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16679 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#16679, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
        v6 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_790e5c4ca21943b9b5e090d3b01ff8bd(v0,v1,v2,v3,v4,v6,v8)
        v2 .= Inf
        for v9 = 1:v4
            v2[v9] <<Finch.initwrite(Inf)>>= v0[v9]
        end
        v3 .= Inf
        for v10 = 1:v4
            if !isequal(v0[v10],Inf)
                for v11 = 1:v6
                    v3[v11] <<min>>= (v0[v10] + v1[v11,v10])
                end
            end
        end
        for v12 = 1:v8
            v0[v12] <<min>>= v3[v12]
        end
        return v2,v0,v3,v1
    end
end)

# block kernel 28
# arguments: ##G_T#16717_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#16679 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16724 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16719, #D_prev#16679, #G_T#16717, #G_stored#16720, #changed#16724, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_60a6e01c62524a658741bb6876932c5d(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v7,v4,v5,v6
    end
end)

# block kernel 29
# arguments: #D_prev#16679 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16679_prev#16725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#16731 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16680 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#16679_prev#16725, ##G_T#16717_stored#16719, #D_new_prev#16731, #D_prev#16679, #G_T#16717, #G_stored#16720, #active#16680, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v11 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_e121116adb744f8b8ad6fe746e8c06cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v19)
        v7 .= Inf
        for v20 = 1:v10
            v7[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        v8 .= Inf
        for v21 = 1:v11
            v8[v21] <<Finch.initwrite(Inf)>>= v1[v21]
        end
        v9 .= Inf
        for v22 = 1:v10
            if !isequal(ifelse(!isequal(v0[v22],v2[v22]),v2[v22],Inf),Inf)
                v9[v22] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v22],v2[v22]),v2[v22],Inf)
            end
        end
        for v23 = 1:v19
            if !isequal(v9[v23],Inf)
                v0[v23] := v2[v23]
            end
        end
        return v7,v3,v8,v0,v4,v5,v9,v2,v6
    end
end)

# block kernel 30
# arguments: #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16680_stored#16718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16717_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#16679_prev#16725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#16731 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16679 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16680 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#16721 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#16722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#16723 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16679_prev#16725, ##G_T#16717_stored#16719, #D_new_prev#16731, #D_prev#16679, #G_T#16717, #G_stored#16720, #active#16680, #push_pull_condition#16723, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b64ff94280ee429489c6f00608124c7b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v10[] <= v11[])
        return v5,v2,v6,v7,v0,v4,v8,v12,v9,v3
    end
end)

# block kernel 31
# arguments: #active#16680 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16679_prev#16725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#16731 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16679 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#16720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#17945 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#16679_prev#16725, ##G_T#16717_stored#16719, #D_new_prev#16731, #D_prev#16679, #G_T#16717, #G_stored#16720, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.ShortCircuitScalar{Inf, Float64}()
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_c0bea22f2c174947af0415f7253d13e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        for v21 = 1:v12
            v10 .= Inf
            for v22 = 1:v11
                v10[] <<min>>= (v0[Finch.follow(v22)] + v1[v22,v21])
            end
            v9[v21] <<min>>= v10[]
        end
        return v2,v3,v4,v5,v1,v6,v7,v9,v8
    end
end)

# block kernel 32
# arguments: #active#16680 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16679_prev#16725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#16731 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16679 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#16679_prev#16725, ##G_T#16717_stored#16719, #D_new_prev#16731, #D_prev#16679, #G_T#16717, #G_stored#16720, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_bd46613f4c5e4cb9973a9a171dfa3291(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v9 .= Inf
        for v20 = 1:v10
            if !isequal(v0[v20],Inf)
                for v21 = 1:v12
                    v9[v21] <<min>>= (v0[v20] + v1[v21,v20])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v1
    end
end)

# block kernel 33
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16679 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16679_prev#16725 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#16731 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16717_stored#16719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16717 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16679_changed#16727 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#16730 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#16733 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#16724 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16717_stored#16719, #D_prev#16679, #G_T#16717, #G_stored#16720, #changed#16724, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_361eeb56a56147ce80dabcc6639ccf95(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v22 = 1:v14
            v0[v22] <<min>>= v1[v22]
        end
        v9 .= false
        for v23 = 1:v15
            v9[] |= !isequal(v2[v23],v3[v23])
        end
        v10 .= false
        for v24 = 1:v13
            v10[] |= !isequal(v0[v24],v2[v24])
        end
        v11 .= false
        for v25 = 1:v14
            v11[] |= !isequal(v1[v25],v4[v25])
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= Finch.or(Finch.or(v9[],v10[]),v11[])
        return v5,v2,v6,v7,v12,v0,v1,v8
    end
end)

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
glam_alloc_6(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1, 1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1)))
glam_alloc_9(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1, 1)))
glam_alloc_10(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_10 = glam_pool(typeof(glam_alloc_10(1)))

function sssp(G, source)
    local _init_arg_16640, D, _ok_16670, _condition_16671, _delta_16642, _start_16643, _ok_16654, _condition_16669, _bucket_16655, _remaining_16656, _condition_16661, _G_T_16702, _G_stored_16705, __G_T_16702_stored_16704, _G_nonfill_16683, __G_T_16709_stored_16712, _lo_16658, _hi_16659, _D_frontier_16644, _count_16657, _condition_16660, __D_frontier_16644_prev_16672, __D_frontier_16644_stored_16703, _push_pull_cost_16706, _push_pull_cost_16707, _push_pull_condition_16708, _D_reached_16645, _short_circuit_17029, _active_16673, _active_result_16684, __active_result_16684_stored_16710, __D_frontier_16644_stored_16711, _push_pull_cost_16714, _push_pull_cost_16715, _push_pull_condition_16716, __D_reached_16645_new_16681, _short_circuit_17266, __D_reached_16645_merged_16682, _G_L_16648, _G_H_16651, _bucket_16662, _remaining_16663, _condition_16668, _lo_16665, _hi_16666, _count_16664, _condition_16667, __D_frontier_16644_prev_16674, __G_L_16648_nonfill_16697, _active_16675, _active_result_16698, __D_reached_16645_new_16695, __D_reached_16645_merged_16696, __G_H_16651_nonfill_16693, __G_L_16648_nonfill_16688, __D_frontier_16644_prev_16676, __D_reached_16645_last_16678, _active_result_16689, __D_reached_16645_new_16686, __D_reached_16645_merged_16687, _active_16677, _active_result_16694, __D_reached_16645_new_16691, __D_reached_16645_merged_16692, _changed_16734, _D_prev_16679, D_new, _G_T_16717, _G_stored_16720, __G_T_16717_stored_16719, _changed_16724, __D_prev_16679_prev_16725, _D_new_prev_16731, _active_16680, __active_16680_stored_16718, _push_pull_cost_16721, _push_pull_cost_16722, _push_pull_condition_16723, _short_circuit_17945, __D_prev_16679_changed_16727, _D_changed_16730, _D_new_changed_16733
    glam_args = (G, source, )
    _init_arg_16640 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_16640, G, source, ) = kernel_945eb76e515646e6917034b19f426cc2(G, source, _init_arg_16640)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16640[]))), Int(_init_arg_16640[])))
    _init_arg_16640 = glam_release!(_init_arg_16640, glam_args)
    _ok_16670 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_16671 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_16671, D, G, ) = kernel_4e7dd4e0eb844778b483cac15d99c806(D, source, G, _ok_16670, _condition_16671, finch_size(G, 0), finch_size(G, 1))
    _ok_16670 = glam_release!(_ok_16670, glam_args)
    if _condition_16671[]
        _condition_16671 = glam_release!(_condition_16671, glam_args)
        _delta_16642 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_16643 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_16654 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_16669 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_16669, _delta_16642, _start_16643, D, G, ) = kernel_0eb95c175ab3440abf5669fd7959a308(D, G, _delta_16642, _start_16643, _ok_16654, _condition_16669, finch_size(D, 0), finch_size(G, 0), finch_size(G, 1))
        _ok_16654 = glam_release!(_ok_16654, glam_args)
        if _condition_16669[]
            _condition_16669 = glam_release!(_condition_16669, glam_args)
            _bucket_16655 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_16656 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_16655, _condition_16661, _delta_16642, _start_16643, D, G, ) = kernel_56a55293a58a4299ba6ab328507cda1e(_delta_16642, _start_16643, D, G, _bucket_16655, _remaining_16656, _condition_16661)
            _remaining_16656 = glam_release!(_remaining_16656, glam_args)
            _G_T_16702 = glam_transpose(G, (1, 0,))
            _G_stored_16705 = glam_dimension_size(G, 1)
            __G_T_16702_stored_16704 = glam_dimension_size(_G_T_16702, 1)
            _G_nonfill_16683 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
            (__G_T_16702_stored_16704, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _condition_16661, _delta_16642, _start_16643, D, G, ) = kernel_1e9c71295b234beb95e5ca4eb66916a9(G, __G_T_16702_stored_16704, _G_T_16702, _G_stored_16705, _bucket_16655, _condition_16661, _delta_16642, _start_16643, D, _G_nonfill_16683, finch_size(G, 0), finch_size(G, 1))
            __G_T_16709_stored_16712 = glam_dimension_size(_G_T_16702, 1)
            while _condition_16661[]
                _condition_16661 = glam_release!(_condition_16661, glam_args)
                _lo_16658 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16659 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_16644 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _count_16657 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_16702_stored_16704, __G_T_16709_stored_16712, _D_frontier_16644, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _condition_16660, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, G, ) = kernel_9ce9cdaf9b8c4509aa0482a5cc6a8259(_start_16643, _bucket_16655, _delta_16642, D, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _G_T_16702, _G_nonfill_16683, _G_stored_16705, G, _lo_16658, _hi_16659, _D_frontier_16644, _count_16657, _condition_16660, finch_size(D, 0), finch_size(_D_frontier_16644, 0))
                _count_16657 = glam_release!(_count_16657, glam_args)
                while _condition_16660[]
                    _condition_16660 = glam_release!(_condition_16660, glam_args)
                    __D_frontier_16644_prev_16672 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_16644, 0), ))
                    (__D_frontier_16644_prev_16672, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _D_frontier_16644, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, G, ) = kernel_a8c5c5ed088d488199fc718e77168898(_D_frontier_16644, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, G, __D_frontier_16644_prev_16672, finch_size(_D_frontier_16644, 0))
                    __D_frontier_16644_stored_16703 = glam_dimension_size(_D_frontier_16644, 0)
                    _push_pull_cost_16706 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_16707 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_16708 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_16644_prev_16672, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _D_frontier_16644, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _push_pull_condition_16708, _start_16643, D, G, ) = kernel_971f7d8b27a442069742014aabe828d8(_G_T_16702, __D_frontier_16644_stored_16703, __G_T_16702_stored_16704, G, _G_stored_16705, __D_frontier_16644_prev_16672, __G_T_16709_stored_16712, _D_frontier_16644, _G_nonfill_16683, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, _push_pull_cost_16706, _push_pull_cost_16707, _push_pull_condition_16708)
                    __D_frontier_16644_stored_16703 = glam_release!(__D_frontier_16644_stored_16703, glam_args)
                    _push_pull_cost_16706 = glam_release!(_push_pull_cost_16706, glam_args)
                    _push_pull_cost_16707 = glam_release!(_push_pull_cost_16707, glam_args)
                    if _push_pull_condition_16708[]
                        _push_pull_condition_16708 = glam_release!(_push_pull_condition_16708, glam_args)
                        _D_reached_16645 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_16702, 0), ))
                        _short_circuit_17029 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_16644_prev_16672, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _D_reached_16645, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, G, ) = kernel_9964abb2467c4a769ead6c8e446d089c(_D_frontier_16644, _G_T_16702, __D_frontier_16644_prev_16672, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, G, _D_reached_16645, _short_circuit_17029, finch_size(_D_frontier_16644, 0), finch_size(_G_T_16702, 0))
                        _D_frontier_16644 = glam_release!(_D_frontier_16644, glam_args)
                        _short_circuit_17029 = glam_release!(_short_circuit_17029, glam_args)
                    else
                        _push_pull_condition_16708 = glam_release!(_push_pull_condition_16708, glam_args)
                        _D_reached_16645 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                        (__D_frontier_16644_prev_16672, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _D_reached_16645, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, G, ) = kernel_11f5048a7d2747e1b45b5fad1b173a1c(_D_frontier_16644, G, __D_frontier_16644_prev_16672, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, _D_reached_16645, finch_size(_D_frontier_16644, 0), finch_size(G, 1))
                        _D_frontier_16644 = glam_release!(_D_frontier_16644, glam_args)
                    end
                    _D_frontier_16644 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_reached_16645, 0), ))
                    _count_16657 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_16644_prev_16672, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _D_frontier_16644, _D_reached_16645, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _condition_16660, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, G, ) = kernel_7414a4a99e754a82b21898fa3f74e6ce(_D_reached_16645, _lo_16658, _hi_16659, D, __D_frontier_16644_prev_16672, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _delta_16642, _start_16643, G, _D_frontier_16644, _count_16657, _condition_16660, finch_size(_D_reached_16645, 0), finch_size(_D_frontier_16644, 0))
                    _count_16657 = glam_release!(_count_16657, glam_args)
                    while _condition_16660[]
                        _condition_16660 = glam_release!(_condition_16660, glam_args)
                        _active_16673 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_16644_prev_16672, 0), ))
                        _active_result_16684 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_nonfill_16683, 1), ))
                        (__D_frontier_16644_prev_16672, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _D_frontier_16644, _D_reached_16645, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _active_result_16684, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, G, ) = kernel_26e4774d55e243e4bd03af0ae8abbcf8(__D_frontier_16644_prev_16672, _D_frontier_16644, _G_nonfill_16683, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _D_reached_16645, _G_T_16702, _G_stored_16705, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, G, _active_16673, _active_result_16684, finch_size(__D_frontier_16644_prev_16672, 0), finch_size(_G_nonfill_16683, 1), finch_size(_active_16673, 0))
                        _active_16673 = glam_release!(_active_16673, glam_args)
                        __active_result_16684_stored_16710 = glam_dimension_size(_active_result_16684, 0)
                        __D_frontier_16644_stored_16711 = glam_dimension_size(_D_frontier_16644, 0)
                        _push_pull_cost_16714 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_16715 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_16716 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_16644_prev_16672, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _D_frontier_16644, _D_reached_16645, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _active_result_16684, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _push_pull_condition_16716, _start_16643, D, G, ) = kernel_9131c1363c7c44ffaa4eec38f508b929(__active_result_16684_stored_16710, _G_T_16702, __D_frontier_16644_stored_16711, __G_T_16709_stored_16712, G, _G_stored_16705, __D_frontier_16644_prev_16672, __G_T_16702_stored_16704, _D_frontier_16644, _D_reached_16645, _G_nonfill_16683, _active_result_16684, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, _push_pull_cost_16714, _push_pull_cost_16715, _push_pull_condition_16716)
                        __D_frontier_16644_stored_16711 = glam_release!(__D_frontier_16644_stored_16711, glam_args)
                        __active_result_16684_stored_16710 = glam_release!(__active_result_16684_stored_16710, glam_args)
                        _push_pull_cost_16714 = glam_release!(_push_pull_cost_16714, glam_args)
                        _push_pull_cost_16715 = glam_release!(_push_pull_cost_16715, glam_args)
                        if _push_pull_condition_16716[]
                            _push_pull_condition_16716 = glam_release!(_push_pull_condition_16716, glam_args)
                            __D_reached_16645_new_16681 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_16684, 0), ))
                            _short_circuit_17266 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_16644_prev_16672, __D_reached_16645_new_16681, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _D_reached_16645, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _active_result_16684, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, G, ) = kernel_afd36d62acec446995408adc017edb5e(_active_result_16684, _D_frontier_16644, _G_T_16702, __D_frontier_16644_prev_16672, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _D_reached_16645, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, G, __D_reached_16645_new_16681, _short_circuit_17266, finch_size(_active_result_16684, 0), finch_size(_D_frontier_16644, 0))
                            _D_frontier_16644 = glam_release!(_D_frontier_16644, glam_args)
                            _short_circuit_17266 = glam_release!(_short_circuit_17266, glam_args)
                        else
                            _push_pull_condition_16716 = glam_release!(_push_pull_condition_16716, glam_args)
                            __D_reached_16645_new_16681 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_16684, 0), ))
                            (__D_frontier_16644_prev_16672, __D_reached_16645_new_16681, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _D_reached_16645, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _active_result_16684, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, G, ) = kernel_1c78fd7aea754f1e85bbf3b3e6e50e63(_active_result_16684, _D_frontier_16644, G, __D_frontier_16644_prev_16672, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _D_reached_16645, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, __D_reached_16645_new_16681, finch_size(_active_result_16684, 0), finch_size(_D_frontier_16644, 0))
                            _D_frontier_16644 = glam_release!(_D_frontier_16644, glam_args)
                        end
                        __D_reached_16645_merged_16682 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_16684, 0), ))
                        _D_frontier_16644 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_16684, 0), ))
                        _count_16657 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_16645, glam_args)
                        (__D_frontier_16644_prev_16672, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _D_frontier_16644, _D_reached_16645, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _condition_16660, _delta_16642, _hi_16659, _lo_16658, _start_16643, D, G, ) = kernel_fff84e68bee149efb7aac4f5e5e26918(_active_result_16684, __D_reached_16645_new_16681, _D_reached_16645, _lo_16658, _hi_16659, D, __D_frontier_16644_prev_16672, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _delta_16642, _start_16643, G, __D_reached_16645_merged_16682, _D_frontier_16644, _count_16657, _condition_16660, finch_size(_active_result_16684, 0), finch_size(__D_reached_16645_merged_16682, 0), finch_size(_D_frontier_16644, 0))
                        __D_reached_16645_new_16681 = glam_release!(__D_reached_16645_new_16681, glam_args)
                        _active_result_16684 = glam_release!(_active_result_16684, glam_args)
                        _count_16657 = glam_release!(_count_16657, glam_args)
                    end
                    _condition_16660 = glam_release!(_condition_16660, glam_args)
                    break
                end
                _condition_16660 = glam_release!(_condition_16660, glam_args)
                _remaining_16656 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_16702_stored_16704, __G_T_16709_stored_16712, _G_T_16702, _G_nonfill_16683, _G_stored_16705, _bucket_16655, _condition_16661, _delta_16642, _start_16643, D, G, ) = kernel_0ca5458181944dbfb1a63195db798997(_bucket_16655, D, _start_16643, _delta_16642, __G_T_16702_stored_16704, __G_T_16709_stored_16712, _G_T_16702, _G_nonfill_16683, _G_stored_16705, G, _remaining_16656, _condition_16661, finch_size(D, 0))
                _D_frontier_16644 = glam_release!(_D_frontier_16644, glam_args)
                _hi_16659 = glam_release!(_hi_16659, glam_args)
                _lo_16658 = glam_release!(_lo_16658, glam_args)
                _remaining_16656 = glam_release!(_remaining_16656, glam_args)
            end
            _condition_16661 = glam_release!(_condition_16661, glam_args)
            __G_T_16702_stored_16704 = glam_release!(__G_T_16702_stored_16704, glam_args)
            __G_T_16709_stored_16712 = glam_release!(__G_T_16709_stored_16712, glam_args)
            _G_T_16702 = glam_release!(_G_T_16702, glam_args)
            _G_nonfill_16683 = glam_release!(_G_nonfill_16683, glam_args)
            _G_stored_16705 = glam_release!(_G_stored_16705, glam_args)
            _bucket_16655 = glam_release!(_bucket_16655, glam_args)
            _delta_16642 = glam_release!(_delta_16642, glam_args)
            _start_16643 = glam_release!(_start_16643, glam_args)
        else
            _condition_16669 = glam_release!(_condition_16669, glam_args)
            _G_L_16648 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_16651 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_16662 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_16663 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_16668 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_16651, _G_L_16648, _bucket_16662, _condition_16668, _delta_16642, _start_16643, D, ) = kernel_93ed271daaf1428096dbc8d7e76e8c77(_delta_16642, G, _start_16643, D, _G_L_16648, _G_H_16651, _bucket_16662, _remaining_16663, _condition_16668, finch_size(G, 0), finch_size(G, 1))
            _remaining_16663 = glam_release!(_remaining_16663, glam_args)
            while _condition_16668[]
                _condition_16668 = glam_release!(_condition_16668, glam_args)
                _lo_16665 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16666 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_16644 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _count_16664 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16667 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_16644, _G_H_16651, _G_L_16648, _bucket_16662, _condition_16667, _delta_16642, _hi_16666, _lo_16665, _start_16643, D, ) = kernel_fbaf0fda70c34df0baaec2ddd4f95485(_start_16643, _bucket_16662, _delta_16642, D, _G_H_16651, _G_L_16648, _lo_16665, _hi_16666, _D_frontier_16644, _count_16664, _condition_16667, finch_size(D, 0), finch_size(_D_frontier_16644, 0))
                _count_16664 = glam_release!(_count_16664, glam_args)
                while _condition_16667[]
                    _condition_16667 = glam_release!(_condition_16667, glam_args)
                    __D_frontier_16644_prev_16674 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_16644, 0), ))
                    _D_reached_16645 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_16644, 0), ))
                    _count_16664 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16667 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __G_L_16648_nonfill_16697 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_16648, 0), finch_size(_D_frontier_16644, 0), ))
                    __D_frontier_16644_prev_16674, _D_frontier_16644 = _D_frontier_16644, __D_frontier_16644_prev_16674
                    (__D_frontier_16644_prev_16674, __G_L_16648_nonfill_16697, _D_frontier_16644, _D_reached_16645, _G_H_16651, _G_L_16648, _bucket_16662, _condition_16667, _delta_16642, _hi_16666, _lo_16665, _start_16643, D, ) = kernel_7bc6fa6fcea64bc994a812064196196d(_D_frontier_16644, _G_L_16648, _lo_16665, _hi_16666, D, _G_H_16651, _bucket_16662, _delta_16642, _start_16643, __D_frontier_16644_prev_16674, _D_reached_16645, _count_16664, _condition_16667, __G_L_16648_nonfill_16697, finch_size(_D_frontier_16644, 0), finch_size(_G_L_16648, 0), finch_size(_G_L_16648, 1), finch_size(__D_frontier_16644_prev_16674, 0), finch_size(_D_reached_16645, 0))
                    _count_16664 = glam_release!(_count_16664, glam_args)
                    while _condition_16667[]
                        _condition_16667 = glam_release!(_condition_16667, glam_args)
                        _active_16675 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_16644_prev_16674, 0), ))
                        _active_result_16698 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_16644_prev_16674, 0), ))
                        __D_reached_16645_new_16695 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_16644_prev_16674, 0), ))
                        __D_reached_16645_merged_16696 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_16644_prev_16674, 0), ))
                        _count_16664 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16667 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_16645, glam_args)
                        (__D_frontier_16644_prev_16674, __G_L_16648_nonfill_16697, _D_frontier_16644, _D_reached_16645, _G_H_16651, _G_L_16648, _bucket_16662, _condition_16667, _delta_16642, _hi_16666, _lo_16665, _start_16643, D, ) = kernel_5ce127fe0d254934b820e7fec6266e8e(__D_frontier_16644_prev_16674, _D_frontier_16644, __G_L_16648_nonfill_16697, _G_L_16648, _D_reached_16645, _lo_16665, _hi_16666, D, _G_H_16651, _bucket_16662, _delta_16642, _start_16643, _active_16675, _active_result_16698, __D_reached_16645_new_16695, __D_reached_16645_merged_16696, _count_16664, _condition_16667, finch_size(__D_frontier_16644_prev_16674, 0), finch_size(_D_frontier_16644, 0), finch_size(__G_L_16648_nonfill_16697, 1), finch_size(_active_16675, 0), finch_size(_active_result_16698, 0), finch_size(__D_reached_16645_merged_16696, 0))
                        __D_reached_16645_new_16695 = glam_release!(__D_reached_16645_new_16695, glam_args)
                        _active_16675 = glam_release!(_active_16675, glam_args)
                        _active_result_16698 = glam_release!(_active_result_16698, glam_args)
                        _count_16664 = glam_release!(_count_16664, glam_args)
                    end
                    _condition_16667 = glam_release!(_condition_16667, glam_args)
                    break
                end
                _condition_16667 = glam_release!(_condition_16667, glam_args)
                _D_frontier_16644 = glam_release!(_D_frontier_16644, glam_args)
                _D_frontier_16644 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _D_reached_16645 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _remaining_16663 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16668 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __G_H_16651_nonfill_16693 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), finch_size(D, 0), ))
                __G_L_16648_nonfill_16688 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_16648, 0), finch_size(_G_L_16648, 1), ))
                (__D_frontier_16644_prev_16676, __D_reached_16645_last_16678, __G_H_16651_nonfill_16693, __G_L_16648_nonfill_16688, _G_H_16651, _G_L_16648, _bucket_16662, _condition_16668, _delta_16642, _start_16643, D, ) = kernel_0a111f35cc8c48c89086f85601c4cba4(D, _lo_16665, _hi_16666, _G_H_16651, _bucket_16662, _start_16643, _delta_16642, _G_L_16648, _D_frontier_16644, _D_reached_16645, _remaining_16663, _condition_16668, __G_H_16651_nonfill_16693, __G_L_16648_nonfill_16688, finch_size(D, 0), finch_size(_G_H_16651, 0), finch_size(_G_H_16651, 1), finch_size(_G_L_16648, 0), finch_size(_G_L_16648, 1), finch_size(_D_frontier_16644, 0), finch_size(_D_reached_16645, 0))
                _hi_16666 = glam_release!(_hi_16666, glam_args)
                _lo_16665 = glam_release!(_lo_16665, glam_args)
                _remaining_16663 = glam_release!(_remaining_16663, glam_args)
                while _condition_16668[]
                    _condition_16668 = glam_release!(_condition_16668, glam_args)
                    _lo_16665 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_16666 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_frontier_16644 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _count_16664 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16667 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_16644_prev_16676, __D_reached_16645_last_16678, __G_H_16651_nonfill_16693, __G_L_16648_nonfill_16688, _D_frontier_16644, _G_H_16651, _G_L_16648, _bucket_16662, _condition_16667, _delta_16642, _hi_16666, _lo_16665, _start_16643, D, ) = kernel_68a6cca96a5b44ae8fd66000d41eff61(_start_16643, _bucket_16662, _delta_16642, D, __D_frontier_16644_prev_16676, __D_reached_16645_last_16678, __G_H_16651_nonfill_16693, __G_L_16648_nonfill_16688, _G_H_16651, _G_L_16648, _lo_16665, _hi_16666, _D_frontier_16644, _count_16664, _condition_16667, finch_size(D, 0), finch_size(_D_frontier_16644, 0))
                    _count_16664 = glam_release!(_count_16664, glam_args)
                    while _condition_16667[]
                        _condition_16667 = glam_release!(_condition_16667, glam_args)
                        __D_frontier_16644_prev_16674 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_16644, 0), ))
                        _D_reached_16645 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_16644, 0), ))
                        _count_16664 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16667 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __D_frontier_16644_prev_16674, _D_frontier_16644 = _D_frontier_16644, __D_frontier_16644_prev_16674
                        (__D_frontier_16644_prev_16674, __D_frontier_16644_prev_16676, __D_reached_16645_last_16678, __G_H_16651_nonfill_16693, __G_L_16648_nonfill_16688, _D_frontier_16644, _D_reached_16645, _G_H_16651, _G_L_16648, _bucket_16662, _condition_16667, _delta_16642, _hi_16666, _lo_16665, _start_16643, D, ) = kernel_d7bdfec476f746a38700419999ffc197(_D_frontier_16644, _G_L_16648, _lo_16665, _hi_16666, D, __D_frontier_16644_prev_16676, __D_reached_16645_last_16678, __G_H_16651_nonfill_16693, __G_L_16648_nonfill_16688, _G_H_16651, _bucket_16662, _delta_16642, _start_16643, __D_frontier_16644_prev_16674, _D_reached_16645, _count_16664, _condition_16667, finch_size(_D_frontier_16644, 0), finch_size(_G_L_16648, 1), finch_size(__D_frontier_16644_prev_16674, 0), finch_size(_D_reached_16645, 0))
                        _count_16664 = glam_release!(_count_16664, glam_args)
                        while _condition_16667[]
                            _condition_16667 = glam_release!(_condition_16667, glam_args)
                            _active_16675 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_16644_prev_16674, 0), ))
                            _active_result_16689 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_16644_prev_16674, 0), ))
                            __D_reached_16645_new_16686 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_16644_prev_16674, 0), ))
                            __D_reached_16645_merged_16687 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_16644_prev_16674, 0), ))
                            _count_16664 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16667 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(_D_reached_16645, glam_args)
                            (__D_frontier_16644_prev_16674, __D_frontier_16644_prev_16676, __D_reached_16645_last_16678, __G_H_16651_nonfill_16693, __G_L_16648_nonfill_16688, _D_frontier_16644, _D_reached_16645, _G_H_16651, _G_L_16648, _bucket_16662, _condition_16667, _delta_16642, _hi_16666, _lo_16665, _start_16643, D, ) = kernel_cb8ec4fd90f446e49d568264df8f5ab6(__D_frontier_16644_prev_16674, _D_frontier_16644, __G_L_16648_nonfill_16688, _G_L_16648, _D_reached_16645, _lo_16665, _hi_16666, D, __D_frontier_16644_prev_16676, __D_reached_16645_last_16678, __G_H_16651_nonfill_16693, _G_H_16651, _bucket_16662, _delta_16642, _start_16643, _active_16675, _active_result_16689, __D_reached_16645_new_16686, __D_reached_16645_merged_16687, _count_16664, _condition_16667, finch_size(__D_frontier_16644_prev_16674, 0), finch_size(_D_frontier_16644, 0), finch_size(__G_L_16648_nonfill_16688, 1), finch_size(_active_16675, 0), finch_size(_active_result_16689, 0), finch_size(__D_reached_16645_merged_16687, 0))
                            __D_reached_16645_new_16686 = glam_release!(__D_reached_16645_new_16686, glam_args)
                            _active_16675 = glam_release!(_active_16675, glam_args)
                            _active_result_16689 = glam_release!(_active_result_16689, glam_args)
                            _count_16664 = glam_release!(_count_16664, glam_args)
                        end
                        _condition_16667 = glam_release!(_condition_16667, glam_args)
                        break
                    end
                    _condition_16667 = glam_release!(_condition_16667, glam_args)
                    _D_frontier_16644 = glam_release!(_D_frontier_16644, glam_args)
                    _D_frontier_16644 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _active_16677 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                    _active_result_16694 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                    __D_reached_16645_new_16691 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    __D_reached_16645_merged_16692 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _remaining_16663 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16668 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(__D_reached_16645_last_16678, glam_args)
                    (__D_frontier_16644_prev_16676, __D_reached_16645_last_16678, __G_H_16651_nonfill_16693, __G_L_16648_nonfill_16688, _G_H_16651, _G_L_16648, _bucket_16662, _condition_16668, _delta_16642, _start_16643, D, ) = kernel_3cce3f9bef6f44a1bbb7410339eb81be(D, _lo_16665, _hi_16666, __D_frontier_16644_prev_16676, __G_H_16651_nonfill_16693, _G_H_16651, __D_reached_16645_last_16678, _bucket_16662, _start_16643, _delta_16642, __G_L_16648_nonfill_16688, _G_L_16648, _D_frontier_16644, _active_16677, _active_result_16694, __D_reached_16645_new_16691, __D_reached_16645_merged_16692, _remaining_16663, _condition_16668, finch_size(D, 0), finch_size(__D_frontier_16644_prev_16676, 0), finch_size(__G_H_16651_nonfill_16693, 1), finch_size(_D_frontier_16644, 0), finch_size(_active_16677, 0), finch_size(_active_result_16694, 0), finch_size(__D_reached_16645_merged_16692, 0))
                    __D_reached_16645_new_16691 = glam_release!(__D_reached_16645_new_16691, glam_args)
                    _D_frontier_16644 = glam_release!(_D_frontier_16644, glam_args)
                    _active_16677 = glam_release!(_active_16677, glam_args)
                    _active_result_16694 = glam_release!(_active_result_16694, glam_args)
                    _hi_16666 = glam_release!(_hi_16666, glam_args)
                    _lo_16665 = glam_release!(_lo_16665, glam_args)
                    _remaining_16663 = glam_release!(_remaining_16663, glam_args)
                end
                _condition_16668 = glam_release!(_condition_16668, glam_args)
                break
            end
            _condition_16668 = glam_release!(_condition_16668, glam_args)
            _G_H_16651 = glam_release!(_G_H_16651, glam_args)
            _G_L_16648 = glam_release!(_G_L_16648, glam_args)
            _bucket_16662 = glam_release!(_bucket_16662, glam_args)
            _delta_16642 = glam_release!(_delta_16642, glam_args)
            _start_16643 = glam_release!(_start_16643, glam_args)
        end
    else
        _condition_16671 = glam_release!(_condition_16671, glam_args)
        _changed_16734 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_16734, D, G, ) = kernel_3250bd584b3d44aeaea12e01e599c1c7(D, G, _changed_16734)
        while _changed_16734[]
            _changed_16734 = glam_release!(_changed_16734, glam_args)
            _D_prev_16679 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), ))
            (_D_prev_16679, D, D_new, G, ) = kernel_790e5c4ca21943b9b5e090d3b01ff8bd(D, G, _D_prev_16679, D_new, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _G_T_16717 = glam_transpose(G, (1, 0,))
            _G_stored_16720 = glam_dimension_size(G, 1)
            __G_T_16717_stored_16719 = glam_dimension_size(_G_T_16717, 1)
            _changed_16724 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_16717_stored_16719, _D_prev_16679, _G_T_16717, _G_stored_16720, _changed_16724, D, D_new, G, ) = kernel_60a6e01c62524a658741bb6876932c5d(__G_T_16717_stored_16719, _D_prev_16679, _G_T_16717, _G_stored_16720, D, D_new, G, _changed_16724)
            while _changed_16724[]
                _changed_16724 = glam_release!(_changed_16724, glam_args)
                __D_prev_16679_prev_16725 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(_D_prev_16679, 0), ))
                _D_new_prev_16731 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D_new, 0), ))
                _active_16680 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_16679, 0), ))
                (__D_prev_16679_prev_16725, __G_T_16717_stored_16719, _D_new_prev_16731, _D_prev_16679, _G_T_16717, _G_stored_16720, _active_16680, D, G, ) = kernel_e121116adb744f8b8ad6fe746e8c06cc(_D_prev_16679, D_new, D, __G_T_16717_stored_16719, _G_T_16717, _G_stored_16720, G, __D_prev_16679_prev_16725, _D_new_prev_16731, _active_16680, finch_size(_D_prev_16679, 0), finch_size(D_new, 0), finch_size(_active_16680, 0))
                D_new = glam_release!(D_new, glam_args)
                __active_16680_stored_16718 = glam_dimension_size(_active_16680, 0)
                _push_pull_cost_16721 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_16722 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_16723 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_prev_16679_prev_16725, __G_T_16717_stored_16719, _D_new_prev_16731, _D_prev_16679, _G_T_16717, _G_stored_16720, _active_16680, _push_pull_condition_16723, D, G, ) = kernel_b64ff94280ee429489c6f00608124c7b(_G_T_16717, __active_16680_stored_16718, __G_T_16717_stored_16719, G, _G_stored_16720, __D_prev_16679_prev_16725, _D_new_prev_16731, _D_prev_16679, _active_16680, D, _push_pull_cost_16721, _push_pull_cost_16722, _push_pull_condition_16723)
                __active_16680_stored_16718 = glam_release!(__active_16680_stored_16718, glam_args)
                _push_pull_cost_16721 = glam_release!(_push_pull_cost_16721, glam_args)
                _push_pull_cost_16722 = glam_release!(_push_pull_cost_16722, glam_args)
                if _push_pull_condition_16723[]
                    _push_pull_condition_16723 = glam_release!(_push_pull_condition_16723, glam_args)
                    D_new = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(_G_T_16717, 0), ))
                    _short_circuit_17945 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_prev_16679_prev_16725, __G_T_16717_stored_16719, _D_new_prev_16731, _D_prev_16679, _G_T_16717, _G_stored_16720, D, D_new, G, ) = kernel_c0bea22f2c174947af0415f7253d13e3(_active_16680, _G_T_16717, __D_prev_16679_prev_16725, __G_T_16717_stored_16719, _D_new_prev_16731, _D_prev_16679, _G_stored_16720, D, G, D_new, _short_circuit_17945, finch_size(_active_16680, 0), finch_size(_G_T_16717, 0))
                    _active_16680 = glam_release!(_active_16680, glam_args)
                    _short_circuit_17945 = glam_release!(_short_circuit_17945, glam_args)
                else
                    _push_pull_condition_16723 = glam_release!(_push_pull_condition_16723, glam_args)
                    D_new = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(G, 1), ))
                    (__D_prev_16679_prev_16725, __G_T_16717_stored_16719, _D_new_prev_16731, _D_prev_16679, _G_T_16717, _G_stored_16720, D, D_new, G, ) = kernel_bd46613f4c5e4cb9973a9a171dfa3291(_active_16680, G, __D_prev_16679_prev_16725, __G_T_16717_stored_16719, _D_new_prev_16731, _D_prev_16679, _G_T_16717, _G_stored_16720, D, D_new, finch_size(_active_16680, 0), finch_size(G, 1))
                    _active_16680 = glam_release!(_active_16680, glam_args)
                end
                __D_prev_16679_changed_16727 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_changed_16730 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_new_changed_16733 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_16724 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_16717_stored_16719, _D_prev_16679, _G_T_16717, _G_stored_16720, _changed_16724, D, D_new, G, ) = kernel_361eeb56a56147ce80dabcc6639ccf95(D, D_new, _D_prev_16679, __D_prev_16679_prev_16725, _D_new_prev_16731, __G_T_16717_stored_16719, _G_T_16717, _G_stored_16720, G, __D_prev_16679_changed_16727, _D_changed_16730, _D_new_changed_16733, _changed_16724, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_16679, 0))
                __D_prev_16679_changed_16727 = glam_release!(__D_prev_16679_changed_16727, glam_args)
                __D_prev_16679_prev_16725 = glam_release!(__D_prev_16679_prev_16725, glam_args)
                _D_changed_16730 = glam_release!(_D_changed_16730, glam_args)
                _D_new_changed_16733 = glam_release!(_D_new_changed_16733, glam_args)
                _D_new_prev_16731 = glam_release!(_D_new_prev_16731, glam_args)
            end
            _changed_16724 = glam_release!(_changed_16724, glam_args)
            break
        end
        _changed_16734 = glam_release!(_changed_16734, glam_args)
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
