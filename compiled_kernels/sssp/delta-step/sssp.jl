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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#14659 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#14659, G, source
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#14689 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#14690 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#14690, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#14661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14662 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#14673 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#14688 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#14688, #delta#14661, #start#14662, D, G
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
# arguments: #delta#14661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14662 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14674 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#14675 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14680 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#14674, #condition#14680, #delta#14661, #start#14662, D, G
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
# arguments: #start#14662 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#14674 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#14677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#14663 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#14676 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14679 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#14663, #bucket#14674, #condition#14679, #delta#14661, #hi#14678, #lo#14677, #start#14662, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_51b97989ffdd4e86847504be8ac830de(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13)
        v5 .= 0.0
        v5[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v7 .= Inf
        for v14 = 1:v10
            if !isequal(ifelse(Finch.and((v3[v14] >= v5[]),(v3[v14] < v6[])),v3[v14],Inf),Inf)
                v7[v14] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v14] >= v5[]),(v3[v14] < v6[])),v3[v14],Inf)
            end
        end
        v8 .= 0
        for v15 = 1:v13
            v8[] += !isequal(v7[v15],Inf)
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v7,v1,v9,v2,v6,v5,v0,v3,v4
    end
end)

# block kernel 5
# arguments: #D_frontier#14663 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#14677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#14674 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14662 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#14664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#14676 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14679 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#14663, #bucket#14674, #condition#14679, #delta#14661, #hi#14678, #lo#14677, #start#14662, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_81fa51db123047e4a6b51c64365e45f1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13,v15)
        v8 .= Inf
        for v16 = 1:v11
            if !isequal(v0[v16],Inf)
                for v17 = 1:v13
                    if !isequal((v0[v16] + v1[v17,v16]),Inf)
                        v8[v17] <<min>>= (v0[v16] + v1[v17,v16])
                    end
                end
            end
        end
        v0 .= Inf
        for v18 = 1:v15
            if !isequal(ifelse(Finch.and(Finch.and((v8[v18] >= v2[]),(v8[v18] < v3[])),!isequal(min(v8[v18],v4[v18]),v4[v18])),v8[v18],Inf),Inf)
                v0[v18] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v8[v18] >= v2[]),(v8[v18] < v3[])),!isequal(min(v8[v18],v4[v18]),v4[v18])),v8[v18],Inf)
            end
        end
        for v19 = 1:v15
            v4[v19] <<min>>= v8[v19]
        end
        v9 .= 0
        for v20 = 1:v11
            v9[] += !isequal(v0[v20],Inf)
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v0,v5,v10,v6,v3,v2,v7,v4,v1
    end
end)

# block kernel 6
# arguments: #bucket#14674 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#14662 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#14675 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14680 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#14674, #condition#14680, #delta#14661, #start#14662, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
    Finch.@finch_kernel function kernel_293e7b1184bc4e04a6397c3a5e9e546e(v0,v1,v2,v3,v4,v5,v6,v7)
        v0[] += 1
        v5 .= 0
        for v10 = 1:v7
            v5[] += Finch.and((v1[v10] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v10],Inf))
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v0,v6,v3,v2,v1,v4
    end
end)

# block kernel 7
# arguments: #delta#14661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#14662 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#14670 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14681 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#14682 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14687 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#14670, #G_L#14667, #bucket#14681, #condition#14687, #delta#14661, #start#14662, D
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

# block kernel 8
# arguments: #start#14662 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#14681 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14670 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#14684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#14663 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#14683 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14686 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#14663, #G_H#14670, #G_L#14667, #bucket#14681, #condition#14686, #delta#14661, #hi#14685, #lo#14684, #start#14662, D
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

# block kernel 9
# arguments: #D_frontier#14663 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#14667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#14684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14670 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14681 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14662 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#14664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#14683 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14686 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#14663, #G_H#14670, #G_L#14667, #bucket#14681, #condition#14686, #delta#14661, #hi#14685, #lo#14684, #start#14662, D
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
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_9c806112ac9d402780416b91bc369d23(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v18)
        v9 .= Inf
        for v19 = 1:v12
            if !isequal(v0[v19],Inf)
                for v20 = 1:v14
                    if !isequal((v0[v19] + v1[v20,v19]),Inf)
                        v9[v20] <<min>>= (v0[v19] + v1[v20,v19])
                    end
                end
            end
        end
        v0 .= Inf
        for v21 = 1:v18
            if !isequal(ifelse(Finch.and(Finch.and((v9[v21] >= v2[]),(v9[v21] < v3[])),!isequal(min(v9[v21],v4[v21]),v4[v21])),v9[v21],Inf),Inf)
                v0[v21] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v9[v21] >= v2[]),(v9[v21] < v3[])),!isequal(min(v9[v21],v4[v21]),v4[v21])),v9[v21],Inf)
            end
        end
        for v22 = 1:v18
            v4[v22] <<min>>= v9[v22]
        end
        v10 .= 0
        for v23 = 1:v12
            v10[] += !isequal(v0[v23],Inf)
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v0,v5,v1,v6,v11,v7,v3,v2,v8,v4
    end
end)

# block kernel 10
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#14684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#14685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#14670 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#14681 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#14662 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#14667 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#14663 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#14664 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#14682 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#14687 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#14670, #G_L#14667, #bucket#14681, #condition#14687, #delta#14661, #start#14662, D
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
        v12 = 1
        v14 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_46ba9e8b7286428190da5eec2baed298(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
        v8 .= Inf
        for v19 = 1:v12
            if !isequal(ifelse(Finch.and((v0[v19] >= v1[]),(v0[v19] < v2[])),v0[v19],Inf),Inf)
                v8[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v19] >= v1[]),(v0[v19] < v2[])),v0[v19],Inf)
            end
        end
        v9 .= Inf
        for v20 = 1:v17
            if !isequal(v8[v20],Inf)
                for v21 = 1:v14
                    if !isequal((v8[v20] + v3[v21,v20]),Inf)
                        v9[v21] <<min>>= (v8[v20] + v3[v21,v20])
                    end
                end
            end
        end
        for v22 = 1:v18
            v0[v22] <<min>>= v9[v22]
        end
        v4[] += 1
        v10 .= 0
        for v23 = 1:v12
            v10[] += Finch.and((v0[v23] >= (v5[] + (v4[] * v6[]))),!isequal(v0[v23],Inf))
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#14691 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#14691, D, G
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

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#14692 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#14691 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#14691, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = 1
        v7 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_0ce8659b14064217842c0c44e9badd82(v0,v1,v2,v3,v4,v5,v7,v9)
        v2 .= Inf
        for v10 = 1:v5
            v2[v10] <<Finch.initwrite(Inf)>>= v0[v10]
        end
        v3 .= Inf
        for v11 = 1:v5
            if !isequal(v0[v11],Inf)
                for v12 = 1:v7
                    v3[v12] <<min>>= (v0[v11] + v1[v12,v11])
                end
            end
        end
        for v13 = 1:v9
            v0[v13] <<min>>= v3[v13]
        end
        v4 .= false
        for v14 = 1:v5
            v4[] |= !isequal(v0[v14],v2[v14])
        end
        return v4,v0,v1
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
glam_alloc_6(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1)))

function sssp(G, source)
    local _init_arg_14659, D, _ok_14689, _condition_14690, _delta_14661, _start_14662, _ok_14673, _condition_14688, _bucket_14674, _remaining_14675, _condition_14680, _lo_14677, _hi_14678, _D_frontier_14663, _count_14676, _condition_14679, _D_reached_14664, _G_L_14667, _G_H_14670, _bucket_14681, _remaining_14682, _condition_14687, _lo_14684, _hi_14685, _count_14683, _condition_14686, _changed_14691, _D_prev_14692, D_new
    glam_args = (G, source, )
    _init_arg_14659 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_14659, G, source, ) = kernel_945eb76e515646e6917034b19f426cc2(G, source, _init_arg_14659)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14659[]))), Int(_init_arg_14659[])))
    _init_arg_14659 = glam_release!(_init_arg_14659, glam_args)
    _ok_14689 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_14690 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_14690, D, G, ) = kernel_4e7dd4e0eb844778b483cac15d99c806(D, source, G, _ok_14689, _condition_14690, finch_size(G, 0), finch_size(G, 1))
    _ok_14689 = glam_release!(_ok_14689, glam_args)
    if _condition_14690[]
        _condition_14690 = glam_release!(_condition_14690, glam_args)
        _delta_14661 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_14662 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_14673 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_14688 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_14688, _delta_14661, _start_14662, D, G, ) = kernel_0eb95c175ab3440abf5669fd7959a308(D, G, _delta_14661, _start_14662, _ok_14673, _condition_14688, finch_size(D, 0), finch_size(G, 0), finch_size(G, 1))
        _ok_14673 = glam_release!(_ok_14673, glam_args)
        if _condition_14688[]
            _condition_14688 = glam_release!(_condition_14688, glam_args)
            _bucket_14674 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_14675 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_14680 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_14674, _condition_14680, _delta_14661, _start_14662, D, G, ) = kernel_56a55293a58a4299ba6ab328507cda1e(_delta_14661, _start_14662, D, G, _bucket_14674, _remaining_14675, _condition_14680)
            _remaining_14675 = glam_release!(_remaining_14675, glam_args)
            while _condition_14680[]
                _condition_14680 = glam_release!(_condition_14680, glam_args)
                _lo_14677 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_14678 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_14663 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_14676 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_14679 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_14663, _bucket_14674, _condition_14679, _delta_14661, _hi_14678, _lo_14677, _start_14662, D, G, ) = kernel_51b97989ffdd4e86847504be8ac830de(_start_14662, _bucket_14674, _delta_14661, D, G, _lo_14677, _hi_14678, _D_frontier_14663, _count_14676, _condition_14679, finch_size(D, 0), finch_size(_D_frontier_14663, 0))
                _count_14676 = glam_release!(_count_14676, glam_args)
                while _condition_14679[]
                    _condition_14679 = glam_release!(_condition_14679, glam_args)
                    _D_reached_14664 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_frontier_14663, 0), ))
                    _count_14676 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_14679 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (_D_frontier_14663, _bucket_14674, _condition_14679, _delta_14661, _hi_14678, _lo_14677, _start_14662, D, G, ) = kernel_81fa51db123047e4a6b51c64365e45f1(_D_frontier_14663, G, _lo_14677, _hi_14678, D, _bucket_14674, _delta_14661, _start_14662, _D_reached_14664, _count_14676, _condition_14679, finch_size(_D_frontier_14663, 0), finch_size(G, 1), finch_size(_D_reached_14664, 0))
                    _D_reached_14664 = glam_release!(_D_reached_14664, glam_args)
                    _count_14676 = glam_release!(_count_14676, glam_args)
                end
                _condition_14679 = glam_release!(_condition_14679, glam_args)
                _remaining_14675 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_14680 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_14674, _condition_14680, _delta_14661, _start_14662, D, G, ) = kernel_293e7b1184bc4e04a6397c3a5e9e546e(_bucket_14674, D, _start_14662, _delta_14661, G, _remaining_14675, _condition_14680, finch_size(D, 0))
                _D_frontier_14663 = glam_release!(_D_frontier_14663, glam_args)
                _hi_14678 = glam_release!(_hi_14678, glam_args)
                _lo_14677 = glam_release!(_lo_14677, glam_args)
                _remaining_14675 = glam_release!(_remaining_14675, glam_args)
            end
            _condition_14680 = glam_release!(_condition_14680, glam_args)
            _bucket_14674 = glam_release!(_bucket_14674, glam_args)
            _delta_14661 = glam_release!(_delta_14661, glam_args)
            _start_14662 = glam_release!(_start_14662, glam_args)
        else
            _condition_14688 = glam_release!(_condition_14688, glam_args)
            _G_L_14667 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_14670 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_14681 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_14682 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_14687 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_14670, _G_L_14667, _bucket_14681, _condition_14687, _delta_14661, _start_14662, D, ) = kernel_93ed271daaf1428096dbc8d7e76e8c77(_delta_14661, G, _start_14662, D, _G_L_14667, _G_H_14670, _bucket_14681, _remaining_14682, _condition_14687, finch_size(G, 0), finch_size(G, 1))
            _remaining_14682 = glam_release!(_remaining_14682, glam_args)
            while _condition_14687[]
                _condition_14687 = glam_release!(_condition_14687, glam_args)
                _lo_14684 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_14685 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_14663 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_14683 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_14686 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_14663, _G_H_14670, _G_L_14667, _bucket_14681, _condition_14686, _delta_14661, _hi_14685, _lo_14684, _start_14662, D, ) = kernel_fbaf0fda70c34df0baaec2ddd4f95485(_start_14662, _bucket_14681, _delta_14661, D, _G_H_14670, _G_L_14667, _lo_14684, _hi_14685, _D_frontier_14663, _count_14683, _condition_14686, finch_size(D, 0), finch_size(_D_frontier_14663, 0))
                _count_14683 = glam_release!(_count_14683, glam_args)
                while _condition_14686[]
                    _condition_14686 = glam_release!(_condition_14686, glam_args)
                    _D_reached_14664 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_frontier_14663, 0), ))
                    _count_14683 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_14686 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (_D_frontier_14663, _G_H_14670, _G_L_14667, _bucket_14681, _condition_14686, _delta_14661, _hi_14685, _lo_14684, _start_14662, D, ) = kernel_9c806112ac9d402780416b91bc369d23(_D_frontier_14663, _G_L_14667, _lo_14684, _hi_14685, D, _G_H_14670, _bucket_14681, _delta_14661, _start_14662, _D_reached_14664, _count_14683, _condition_14686, finch_size(_D_frontier_14663, 0), finch_size(_G_L_14667, 1), finch_size(_D_reached_14664, 0))
                    _D_reached_14664 = glam_release!(_D_reached_14664, glam_args)
                    _count_14683 = glam_release!(_count_14683, glam_args)
                end
                _condition_14686 = glam_release!(_condition_14686, glam_args)
                _D_frontier_14663 = glam_release!(_D_frontier_14663, glam_args)
                _D_frontier_14663 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_14664 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _remaining_14682 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_14687 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_14670, _G_L_14667, _bucket_14681, _condition_14687, _delta_14661, _start_14662, D, ) = kernel_46ba9e8b7286428190da5eec2baed298(D, _lo_14684, _hi_14685, _G_H_14670, _bucket_14681, _start_14662, _delta_14661, _G_L_14667, _D_frontier_14663, _D_reached_14664, _remaining_14682, _condition_14687, finch_size(D, 0), finch_size(_G_H_14670, 1), finch_size(_D_frontier_14663, 0), finch_size(_D_reached_14664, 0))
                _D_frontier_14663 = glam_release!(_D_frontier_14663, glam_args)
                _D_reached_14664 = glam_release!(_D_reached_14664, glam_args)
                _hi_14685 = glam_release!(_hi_14685, glam_args)
                _lo_14684 = glam_release!(_lo_14684, glam_args)
                _remaining_14682 = glam_release!(_remaining_14682, glam_args)
            end
            _condition_14687 = glam_release!(_condition_14687, glam_args)
            _G_H_14670 = glam_release!(_G_H_14670, glam_args)
            _G_L_14667 = glam_release!(_G_L_14667, glam_args)
            _bucket_14681 = glam_release!(_bucket_14681, glam_args)
            _delta_14661 = glam_release!(_delta_14661, glam_args)
            _start_14662 = glam_release!(_start_14662, glam_args)
        end
    else
        _condition_14690 = glam_release!(_condition_14690, glam_args)
        _changed_14691 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_14691, D, G, ) = kernel_3250bd584b3d44aeaea12e01e599c1c7(D, G, _changed_14691)
        while _changed_14691[]
            _changed_14691 = glam_release!(_changed_14691, glam_args)
            _D_prev_14692 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
            _changed_14691 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_changed_14691, D, G, ) = kernel_0ce8659b14064217842c0c44e9badd82(D, G, _D_prev_14692, D_new, _changed_14691, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _D_prev_14692 = glam_release!(_D_prev_14692, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_14691 = glam_release!(_changed_14691, glam_args)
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
