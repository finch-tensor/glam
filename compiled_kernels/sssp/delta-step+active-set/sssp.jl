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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#14988 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#14988, G, source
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#15018 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#15019 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#15019, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#15002 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#15017 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#15017, #delta#14990, #start#14991, D, G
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#15003 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#15004 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15009 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#15031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: #G_nonfill#15031, #bucket#15003, #condition#15009, #delta#14990, #start#14991, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_c0a16729a415458f94ee033f2d4e4da0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        v7 .= false
        for v13 = 1:v8
            for v14 = 1:v9
                if !isequal(!isequal(v0[v14,v13],Inf),false)
                    v7[v14,v13] <<Finch.initwrite(false)>>= !isequal(v0[v14,v13],Inf)
                end
            end
        end
        return v7,v4,v6,v1,v2,v3,v0
    end
end)

# block kernel 4
# arguments: #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#15003 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#15031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#15006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#14992 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#15005 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15008 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#14992, #G_nonfill#15031, #bucket#15003, #condition#15008, #delta#14990, #hi#15007, #lo#15006, #start#14991, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_a0f4d98680e04a4bb93a989b135f6199(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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
        return v8,v4,v1,v10,v2,v7,v6,v0,v3,v5
    end
end)

# block kernel 5
# arguments: #D_frontier#14992 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#15006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#15031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#15003 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#14992_prev#15020 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#14993 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#15005 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15008 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#14992_prev#15020, #D_frontier#14992, #D_reached#14993, #G_nonfill#15031, #bucket#15003, #condition#15008, #delta#14990, #hi#15007, #lo#15006, #start#14991, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v15 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_a5b83e1d0e38453388756b694f6d9d68(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v19,v20)
        v10 .= Inf
        for v21 = 1:v19
            if !isequal(v9[v21],Inf)
                for v22 = 1:v15
                    if !isequal((v9[v21] + v1[v22,v21]),Inf)
                        v10[v22] <<min>>= (v9[v21] + v1[v22,v21])
                    end
                end
            end
        end
        v0 .= Inf
        for v23 = 1:v20
            if !isequal(ifelse(Finch.and(Finch.and((v10[v23] >= v2[]),(v10[v23] < v3[])),!isequal(min(v10[v23],v4[v23]),v4[v23])),v10[v23],Inf),Inf)
                v0[v23] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v10[v23] >= v2[]),(v10[v23] < v3[])),!isequal(min(v10[v23],v4[v23]),v4[v23])),v10[v23],Inf)
            end
        end
        for v24 = 1:v20
            v4[v24] <<min>>= v10[v24]
        end
        v11 .= 0
        for v25 = 1:v13
            v11[] += !isequal(v0[v25],Inf)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v9,v0,v10,v5,v6,v12,v7,v3,v2,v8,v4,v1
    end
end)

# block kernel 6
# arguments: ##D_frontier#14992_prev#15020 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#14992 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#15031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#14993 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#15006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#15003 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#15021 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#15032 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#14993_new#15029 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14993_merged#15030 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#15005 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15008 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#14992_prev#15020, #D_frontier#14992, #D_reached#14993, #G_nonfill#15031, #bucket#15003, #condition#15008, #delta#14990, #hi#15007, #lo#15006, #start#14991, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = 1
        v18 = 1
        v20 = 1
        v25 = 1
        v26 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_c6dcf5e5258e4eed834d5fa53121987e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v25,v26,v28)
        v11 .= false
        for v29 = 1:v17
            if !isequal(!isequal(v0[v29],v1[v29]),false)
                v11[v29] <<Finch.initwrite(false)>>= !isequal(v0[v29],v1[v29])
            end
        end
        for v30 = 1:v25
            if v11[v30]
                v0[v30] := v1[v30]
            end
        end
        v12 .= false
        for v31 = 1:v25
            if !isequal(v11[v31],false)
                for v32 = 1:v20
                    if !isequal(Finch.and(v11[v31],v2[v32,v31]),false)
                        v12[v32] |= Finch.and(v11[v31],v2[v32,v31])
                    end
                end
            end
        end
        v13 .= Inf
        for v33 = 1:v18
            if !isequal(v1[v33],Inf)
                for v34 = 1:v26
                    if !isequal((ifelse(v12[Finch.follow(v34)],0,Inf) + v1[v33] + v3[v34,v33]),Inf)
                        v13[v34] <<min>>= (ifelse(v12[Finch.follow(v34)],0,Inf) + v1[v33] + v3[v34,v33])
                    end
                end
            end
        end
        v14 .= Inf
        for v35 = 1:v26
            if !isequal(ifelse(v12[v35],v13[v35],v4[v35]),Inf)
                v14[v35] <<Finch.initwrite(Inf)>>= ifelse(v12[v35],v13[v35],v4[v35])
            end
        end
        v1 .= Inf
        for v36 = 1:v28
            if !isequal(ifelse(Finch.and(Finch.and((v14[v36] >= v5[]),(v14[v36] < v6[])),!isequal(min(v14[v36],v7[v36]),v7[v36])),v14[v36],Inf),Inf)
                v1[v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v14[v36] >= v5[]),(v14[v36] < v6[])),!isequal(min(v14[v36],v7[v36]),v7[v36])),v14[v36],Inf)
            end
        end
        for v37 = 1:v28
            v7[v37] <<min>>= v14[v37]
        end
        v15 .= 0
        for v38 = 1:v18
            v15[] += !isequal(v1[v38],Inf)
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v0,v1,v14,v2,v8,v16,v9,v6,v5,v10,v7,v3
    end
end)

# block kernel 7
# arguments: #bucket#15003 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#15031 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#15004 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15009 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_nonfill#15031, #bucket#15003, #condition#15009, #delta#14990, #start#14991, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
    Finch.@finch_kernel function kernel_c61d066bd1f74a5084ef469d4db205ef(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v0[] += 1
        v6 .= 0
        for v13 = 1:v8
            v6[] += Finch.and((v1[v13] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v13],Inf))
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v4,v0,v7,v3,v2,v1,v5
    end
end)

# block kernel 8
# arguments: #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#14996 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#14999 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#15010 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#15011 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15016 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#14999, #G_L#14996, #bucket#15010, #condition#15016, #delta#14990, #start#14991, D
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

# block kernel 9
# arguments: #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#15010 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14999 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14996 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#15013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#14992 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#15012 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15015 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#14992, #G_H#14999, #G_L#14996, #bucket#15010, #condition#15015, #delta#14990, #hi#15014, #lo#15013, #start#14991, D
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

# block kernel 10
# arguments: #D_frontier#14992 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#14996 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#15013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14999 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#15010 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#14992_prev#15022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#14993 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#15012 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15015 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#14996_nonfill#15045 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#14992_prev#15022, ##G_L#14996_nonfill#15045, #D_frontier#14992, #D_reached#14993, #G_H#14999, #G_L#14996, #bucket#15010, #condition#15015, #delta#14990, #hi#15014, #lo#15013, #start#14991, D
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

# block kernel 11
# arguments: ##D_frontier#14992_prev#15022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#14992 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#14996_nonfill#15045 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#14996 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#14993 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#15013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#14999 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#15010 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#15023 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#15046 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#14993_new#15043 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14993_merged#15044 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#15012 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15015 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#14992_prev#15022, ##G_L#14996_nonfill#15045, #D_frontier#14992, #D_reached#14993, #G_H#14999, #G_L#14996, #bucket#15010, #condition#15015, #delta#14990, #hi#15014, #lo#15013, #start#14991, D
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

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#15013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#14999 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#15010 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#14996 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#14992 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#14993 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#15011 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15016 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_H#14999_nonfill#15041 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#14996_nonfill#15036 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#14992_prev#15024, ##D_reached#14993_last#15026, ##G_H#14999_nonfill#15041, ##G_L#14996_nonfill#15036, #G_H#14999, #G_L#14996, #bucket#15010, #condition#15016, #delta#14990, #start#14991, D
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

# block kernel 13
# arguments: #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#15010 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#14992_prev#15024 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14993_last#15026 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#14999_nonfill#15041 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#14996_nonfill#15036 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#14999 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#14996 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#15013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#14992 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#15012 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15015 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#14992_prev#15024, ##D_reached#14993_last#15026, ##G_H#14999_nonfill#15041, ##G_L#14996_nonfill#15036, #D_frontier#14992, #G_H#14999, #G_L#14996, #bucket#15010, #condition#15015, #delta#14990, #hi#15014, #lo#15013, #start#14991, D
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

# block kernel 14
# arguments: #D_frontier#14992 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#14996 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#15013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#14992_prev#15024 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14993_last#15026 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#14999_nonfill#15041 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#14996_nonfill#15036 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#14999 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#15010 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#14992_prev#15022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#14993 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#15012 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15015 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#14992_prev#15022, ##D_frontier#14992_prev#15024, ##D_reached#14993_last#15026, ##G_H#14999_nonfill#15041, ##G_L#14996_nonfill#15036, #D_frontier#14992, #D_reached#14993, #G_H#14999, #G_L#14996, #bucket#15010, #condition#15015, #delta#14990, #hi#15014, #lo#15013, #start#14991, D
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

# block kernel 15
# arguments: ##D_frontier#14992_prev#15022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#14992 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#14996_nonfill#15036 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#14996 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#14993 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#15013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#14992_prev#15024 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14993_last#15026 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#14999_nonfill#15041 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#14999 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#15010 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#15023 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#15037 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#14993_new#15034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14993_merged#15035 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#15012 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15015 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#14992_prev#15022, ##D_frontier#14992_prev#15024, ##D_reached#14993_last#15026, ##G_H#14999_nonfill#15041, ##G_L#14996_nonfill#15036, #D_frontier#14992, #D_reached#14993, #G_H#14999, #G_L#14996, #bucket#15010, #condition#15015, #delta#14990, #hi#15014, #lo#15013, #start#14991, D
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

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#15013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#15014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#14992_prev#15024 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#14999_nonfill#15041 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#14999 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#14993_last#15026 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#15010 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#14991 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#14990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#14996_nonfill#15036 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#14996 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#14992 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#15025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#15042 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#14993_new#15039 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#14993_merged#15040 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#15011 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#15016 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#14992_prev#15024, ##D_reached#14993_last#15026, ##G_H#14999_nonfill#15041, ##G_L#14996_nonfill#15036, #G_H#14999, #G_L#14996, #bucket#15010, #condition#15016, #delta#14990, #start#14991, D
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

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#15057 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#15057, D, G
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

# block kernel 18
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#15050 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#15027, #changed#15050, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = 1
        v7 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_cbe66d6c6ffc450593ac3cdf44662131(v0,v1,v2,v3,v4,v5,v7,v9)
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
        v4[] <<Finch.initwrite(false)>>= true
        return v2,v4,v0,v1
    end
end)

# block kernel 19
# arguments: #D_prev#15027 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15027_prev#15051 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#15028 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15027_changed#15053 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#15056 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#15050 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#15027, #changed#15050, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v12 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_69c44ff891f0497493f2d3047131970d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12,v14,v15)
        v3 .= Inf
        for v16 = 1:v9
            v3[v16] <<Finch.initwrite(Inf)>>= v0[v16]
        end
        v4 .= Inf
        for v17 = 1:v9
            if !isequal(ifelse(!isequal(v0[v17],v1[v17]),v1[v17],Inf),Inf)
                v4[v17] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v17],v1[v17]),v1[v17],Inf)
            end
        end
        for v18 = 1:v14
            if !isequal(v4[v18],Inf)
                v0[v18] := v1[v18]
            end
        end
        v5 .= Inf
        for v19 = 1:v14
            if !isequal(v4[v19],Inf)
                for v20 = 1:v12
                    v5[v20] <<min>>= (v4[v19] + v2[v20,v19])
                end
            end
        end
        for v21 = 1:v15
            v1[v21] <<min>>= v5[v21]
        end
        v6 .= false
        for v22 = 1:v9
            v6[] |= !isequal(v0[v22],v3[v22])
        end
        v7 .= false
        for v23 = 1:v10
            v7[] |= !isequal(v1[v23],v0[v23])
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= Finch.or(v6[],v7[])
        return v0,v8,v1,v2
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
    local _init_arg_14988, D, _ok_15018, _condition_15019, _delta_14990, _start_14991, _ok_15002, _condition_15017, _bucket_15003, _remaining_15004, _condition_15009, _G_nonfill_15031, _lo_15006, _hi_15007, _D_frontier_14992, _count_15005, _condition_15008, __D_frontier_14992_prev_15020, _D_reached_14993, _active_15021, _active_result_15032, __D_reached_14993_new_15029, __D_reached_14993_merged_15030, _G_L_14996, _G_H_14999, _bucket_15010, _remaining_15011, _condition_15016, _lo_15013, _hi_15014, _count_15012, _condition_15015, __D_frontier_14992_prev_15022, __G_L_14996_nonfill_15045, _active_15023, _active_result_15046, __D_reached_14993_new_15043, __D_reached_14993_merged_15044, __G_H_14999_nonfill_15041, __G_L_14996_nonfill_15036, __D_frontier_14992_prev_15024, __D_reached_14993_last_15026, _active_result_15037, __D_reached_14993_new_15034, __D_reached_14993_merged_15035, _active_15025, _active_result_15042, __D_reached_14993_new_15039, __D_reached_14993_merged_15040, _changed_15057, _D_prev_15027, D_new, _changed_15050, __D_prev_15027_prev_15051, _active_15028, __D_prev_15027_changed_15053, _D_changed_15056
    glam_args = (G, source, )
    _init_arg_14988 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_14988, G, source, ) = kernel_945eb76e515646e6917034b19f426cc2(G, source, _init_arg_14988)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14988[]))), Int(_init_arg_14988[])))
    _init_arg_14988 = glam_release!(_init_arg_14988, glam_args)
    _ok_15018 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_15019 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_15019, D, G, ) = kernel_4e7dd4e0eb844778b483cac15d99c806(D, source, G, _ok_15018, _condition_15019, finch_size(G, 0), finch_size(G, 1))
    _ok_15018 = glam_release!(_ok_15018, glam_args)
    if _condition_15019[]
        _condition_15019 = glam_release!(_condition_15019, glam_args)
        _delta_14990 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_14991 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_15002 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_15017 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_15017, _delta_14990, _start_14991, D, G, ) = kernel_0eb95c175ab3440abf5669fd7959a308(D, G, _delta_14990, _start_14991, _ok_15002, _condition_15017, finch_size(D, 0), finch_size(G, 0), finch_size(G, 1))
        _ok_15002 = glam_release!(_ok_15002, glam_args)
        if _condition_15017[]
            _condition_15017 = glam_release!(_condition_15017, glam_args)
            _bucket_15003 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_15004 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_15009 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _G_nonfill_15031 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
            (_G_nonfill_15031, _bucket_15003, _condition_15009, _delta_14990, _start_14991, D, G, ) = kernel_c0a16729a415458f94ee033f2d4e4da0(G, _delta_14990, _start_14991, D, _bucket_15003, _remaining_15004, _condition_15009, _G_nonfill_15031, finch_size(G, 0), finch_size(G, 1))
            _remaining_15004 = glam_release!(_remaining_15004, glam_args)
            while _condition_15009[]
                _condition_15009 = glam_release!(_condition_15009, glam_args)
                _lo_15006 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_15007 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_14992 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _count_15005 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_15008 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_14992, _G_nonfill_15031, _bucket_15003, _condition_15008, _delta_14990, _hi_15007, _lo_15006, _start_14991, D, G, ) = kernel_a0f4d98680e04a4bb93a989b135f6199(_start_14991, _bucket_15003, _delta_14990, D, _G_nonfill_15031, G, _lo_15006, _hi_15007, _D_frontier_14992, _count_15005, _condition_15008, finch_size(D, 0), finch_size(_D_frontier_14992, 0))
                _count_15005 = glam_release!(_count_15005, glam_args)
                while _condition_15008[]
                    _condition_15008 = glam_release!(_condition_15008, glam_args)
                    __D_frontier_14992_prev_15020 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_14992, 0), ))
                    _D_reached_14993 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_14992, 0), ))
                    _count_15005 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_15008 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_frontier_14992_prev_15020, _D_frontier_14992 = _D_frontier_14992, __D_frontier_14992_prev_15020
                    (__D_frontier_14992_prev_15020, _D_frontier_14992, _D_reached_14993, _G_nonfill_15031, _bucket_15003, _condition_15008, _delta_14990, _hi_15007, _lo_15006, _start_14991, D, G, ) = kernel_a5b83e1d0e38453388756b694f6d9d68(_D_frontier_14992, G, _lo_15006, _hi_15007, D, _G_nonfill_15031, _bucket_15003, _delta_14990, _start_14991, __D_frontier_14992_prev_15020, _D_reached_14993, _count_15005, _condition_15008, finch_size(_D_frontier_14992, 0), finch_size(G, 1), finch_size(__D_frontier_14992_prev_15020, 0), finch_size(_D_reached_14993, 0))
                    _count_15005 = glam_release!(_count_15005, glam_args)
                    while _condition_15008[]
                        _condition_15008 = glam_release!(_condition_15008, glam_args)
                        _active_15021 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_14992_prev_15020, 0), ))
                        _active_result_15032 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_14992_prev_15020, 0), ))
                        __D_reached_14993_new_15029 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_14992_prev_15020, 0), ))
                        __D_reached_14993_merged_15030 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_14992_prev_15020, 0), ))
                        _count_15005 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_15008 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_14993, glam_args)
                        (__D_frontier_14992_prev_15020, _D_frontier_14992, _D_reached_14993, _G_nonfill_15031, _bucket_15003, _condition_15008, _delta_14990, _hi_15007, _lo_15006, _start_14991, D, G, ) = kernel_c6dcf5e5258e4eed834d5fa53121987e(__D_frontier_14992_prev_15020, _D_frontier_14992, _G_nonfill_15031, G, _D_reached_14993, _lo_15006, _hi_15007, D, _bucket_15003, _delta_14990, _start_14991, _active_15021, _active_result_15032, __D_reached_14993_new_15029, __D_reached_14993_merged_15030, _count_15005, _condition_15008, finch_size(__D_frontier_14992_prev_15020, 0), finch_size(_D_frontier_14992, 0), finch_size(_G_nonfill_15031, 1), finch_size(_active_15021, 0), finch_size(_active_result_15032, 0), finch_size(__D_reached_14993_merged_15030, 0))
                        __D_reached_14993_new_15029 = glam_release!(__D_reached_14993_new_15029, glam_args)
                        _active_15021 = glam_release!(_active_15021, glam_args)
                        _active_result_15032 = glam_release!(_active_result_15032, glam_args)
                        _count_15005 = glam_release!(_count_15005, glam_args)
                    end
                    _condition_15008 = glam_release!(_condition_15008, glam_args)
                    break
                end
                _condition_15008 = glam_release!(_condition_15008, glam_args)
                _remaining_15004 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_15009 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_nonfill_15031, _bucket_15003, _condition_15009, _delta_14990, _start_14991, D, G, ) = kernel_c61d066bd1f74a5084ef469d4db205ef(_bucket_15003, D, _start_14991, _delta_14990, _G_nonfill_15031, G, _remaining_15004, _condition_15009, finch_size(D, 0))
                _D_frontier_14992 = glam_release!(_D_frontier_14992, glam_args)
                _hi_15007 = glam_release!(_hi_15007, glam_args)
                _lo_15006 = glam_release!(_lo_15006, glam_args)
                _remaining_15004 = glam_release!(_remaining_15004, glam_args)
            end
            _condition_15009 = glam_release!(_condition_15009, glam_args)
            _G_nonfill_15031 = glam_release!(_G_nonfill_15031, glam_args)
            _bucket_15003 = glam_release!(_bucket_15003, glam_args)
            _delta_14990 = glam_release!(_delta_14990, glam_args)
            _start_14991 = glam_release!(_start_14991, glam_args)
        else
            _condition_15017 = glam_release!(_condition_15017, glam_args)
            _G_L_14996 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_14999 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_15010 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_15011 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_15016 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_14999, _G_L_14996, _bucket_15010, _condition_15016, _delta_14990, _start_14991, D, ) = kernel_93ed271daaf1428096dbc8d7e76e8c77(_delta_14990, G, _start_14991, D, _G_L_14996, _G_H_14999, _bucket_15010, _remaining_15011, _condition_15016, finch_size(G, 0), finch_size(G, 1))
            _remaining_15011 = glam_release!(_remaining_15011, glam_args)
            while _condition_15016[]
                _condition_15016 = glam_release!(_condition_15016, glam_args)
                _lo_15013 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_15014 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_14992 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _count_15012 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_15015 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_14992, _G_H_14999, _G_L_14996, _bucket_15010, _condition_15015, _delta_14990, _hi_15014, _lo_15013, _start_14991, D, ) = kernel_fbaf0fda70c34df0baaec2ddd4f95485(_start_14991, _bucket_15010, _delta_14990, D, _G_H_14999, _G_L_14996, _lo_15013, _hi_15014, _D_frontier_14992, _count_15012, _condition_15015, finch_size(D, 0), finch_size(_D_frontier_14992, 0))
                _count_15012 = glam_release!(_count_15012, glam_args)
                while _condition_15015[]
                    _condition_15015 = glam_release!(_condition_15015, glam_args)
                    __D_frontier_14992_prev_15022 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_14992, 0), ))
                    _D_reached_14993 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_14992, 0), ))
                    _count_15012 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_15015 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __G_L_14996_nonfill_15045 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_14996, 0), finch_size(_D_frontier_14992, 0), ))
                    __D_frontier_14992_prev_15022, _D_frontier_14992 = _D_frontier_14992, __D_frontier_14992_prev_15022
                    (__D_frontier_14992_prev_15022, __G_L_14996_nonfill_15045, _D_frontier_14992, _D_reached_14993, _G_H_14999, _G_L_14996, _bucket_15010, _condition_15015, _delta_14990, _hi_15014, _lo_15013, _start_14991, D, ) = kernel_7bc6fa6fcea64bc994a812064196196d(_D_frontier_14992, _G_L_14996, _lo_15013, _hi_15014, D, _G_H_14999, _bucket_15010, _delta_14990, _start_14991, __D_frontier_14992_prev_15022, _D_reached_14993, _count_15012, _condition_15015, __G_L_14996_nonfill_15045, finch_size(_D_frontier_14992, 0), finch_size(_G_L_14996, 0), finch_size(_G_L_14996, 1), finch_size(__D_frontier_14992_prev_15022, 0), finch_size(_D_reached_14993, 0))
                    _count_15012 = glam_release!(_count_15012, glam_args)
                    while _condition_15015[]
                        _condition_15015 = glam_release!(_condition_15015, glam_args)
                        _active_15023 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_14992_prev_15022, 0), ))
                        _active_result_15046 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_14992_prev_15022, 0), ))
                        __D_reached_14993_new_15043 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_14992_prev_15022, 0), ))
                        __D_reached_14993_merged_15044 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_14992_prev_15022, 0), ))
                        _count_15012 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_15015 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_14993, glam_args)
                        (__D_frontier_14992_prev_15022, __G_L_14996_nonfill_15045, _D_frontier_14992, _D_reached_14993, _G_H_14999, _G_L_14996, _bucket_15010, _condition_15015, _delta_14990, _hi_15014, _lo_15013, _start_14991, D, ) = kernel_5ce127fe0d254934b820e7fec6266e8e(__D_frontier_14992_prev_15022, _D_frontier_14992, __G_L_14996_nonfill_15045, _G_L_14996, _D_reached_14993, _lo_15013, _hi_15014, D, _G_H_14999, _bucket_15010, _delta_14990, _start_14991, _active_15023, _active_result_15046, __D_reached_14993_new_15043, __D_reached_14993_merged_15044, _count_15012, _condition_15015, finch_size(__D_frontier_14992_prev_15022, 0), finch_size(_D_frontier_14992, 0), finch_size(__G_L_14996_nonfill_15045, 1), finch_size(_active_15023, 0), finch_size(_active_result_15046, 0), finch_size(__D_reached_14993_merged_15044, 0))
                        __D_reached_14993_new_15043 = glam_release!(__D_reached_14993_new_15043, glam_args)
                        _active_15023 = glam_release!(_active_15023, glam_args)
                        _active_result_15046 = glam_release!(_active_result_15046, glam_args)
                        _count_15012 = glam_release!(_count_15012, glam_args)
                    end
                    _condition_15015 = glam_release!(_condition_15015, glam_args)
                    break
                end
                _condition_15015 = glam_release!(_condition_15015, glam_args)
                _D_frontier_14992 = glam_release!(_D_frontier_14992, glam_args)
                _D_frontier_14992 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _D_reached_14993 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _remaining_15011 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_15016 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __G_H_14999_nonfill_15041 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), finch_size(D, 0), ))
                __G_L_14996_nonfill_15036 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_14996, 0), finch_size(_G_L_14996, 1), ))
                (__D_frontier_14992_prev_15024, __D_reached_14993_last_15026, __G_H_14999_nonfill_15041, __G_L_14996_nonfill_15036, _G_H_14999, _G_L_14996, _bucket_15010, _condition_15016, _delta_14990, _start_14991, D, ) = kernel_0a111f35cc8c48c89086f85601c4cba4(D, _lo_15013, _hi_15014, _G_H_14999, _bucket_15010, _start_14991, _delta_14990, _G_L_14996, _D_frontier_14992, _D_reached_14993, _remaining_15011, _condition_15016, __G_H_14999_nonfill_15041, __G_L_14996_nonfill_15036, finch_size(D, 0), finch_size(_G_H_14999, 0), finch_size(_G_H_14999, 1), finch_size(_G_L_14996, 0), finch_size(_G_L_14996, 1), finch_size(_D_frontier_14992, 0), finch_size(_D_reached_14993, 0))
                _hi_15014 = glam_release!(_hi_15014, glam_args)
                _lo_15013 = glam_release!(_lo_15013, glam_args)
                _remaining_15011 = glam_release!(_remaining_15011, glam_args)
                while _condition_15016[]
                    _condition_15016 = glam_release!(_condition_15016, glam_args)
                    _lo_15013 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_15014 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_frontier_14992 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _count_15012 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_15015 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_14992_prev_15024, __D_reached_14993_last_15026, __G_H_14999_nonfill_15041, __G_L_14996_nonfill_15036, _D_frontier_14992, _G_H_14999, _G_L_14996, _bucket_15010, _condition_15015, _delta_14990, _hi_15014, _lo_15013, _start_14991, D, ) = kernel_68a6cca96a5b44ae8fd66000d41eff61(_start_14991, _bucket_15010, _delta_14990, D, __D_frontier_14992_prev_15024, __D_reached_14993_last_15026, __G_H_14999_nonfill_15041, __G_L_14996_nonfill_15036, _G_H_14999, _G_L_14996, _lo_15013, _hi_15014, _D_frontier_14992, _count_15012, _condition_15015, finch_size(D, 0), finch_size(_D_frontier_14992, 0))
                    _count_15012 = glam_release!(_count_15012, glam_args)
                    while _condition_15015[]
                        _condition_15015 = glam_release!(_condition_15015, glam_args)
                        __D_frontier_14992_prev_15022 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_14992, 0), ))
                        _D_reached_14993 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_14992, 0), ))
                        _count_15012 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_15015 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __D_frontier_14992_prev_15022, _D_frontier_14992 = _D_frontier_14992, __D_frontier_14992_prev_15022
                        (__D_frontier_14992_prev_15022, __D_frontier_14992_prev_15024, __D_reached_14993_last_15026, __G_H_14999_nonfill_15041, __G_L_14996_nonfill_15036, _D_frontier_14992, _D_reached_14993, _G_H_14999, _G_L_14996, _bucket_15010, _condition_15015, _delta_14990, _hi_15014, _lo_15013, _start_14991, D, ) = kernel_d7bdfec476f746a38700419999ffc197(_D_frontier_14992, _G_L_14996, _lo_15013, _hi_15014, D, __D_frontier_14992_prev_15024, __D_reached_14993_last_15026, __G_H_14999_nonfill_15041, __G_L_14996_nonfill_15036, _G_H_14999, _bucket_15010, _delta_14990, _start_14991, __D_frontier_14992_prev_15022, _D_reached_14993, _count_15012, _condition_15015, finch_size(_D_frontier_14992, 0), finch_size(_G_L_14996, 1), finch_size(__D_frontier_14992_prev_15022, 0), finch_size(_D_reached_14993, 0))
                        _count_15012 = glam_release!(_count_15012, glam_args)
                        while _condition_15015[]
                            _condition_15015 = glam_release!(_condition_15015, glam_args)
                            _active_15023 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_14992_prev_15022, 0), ))
                            _active_result_15037 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_14992_prev_15022, 0), ))
                            __D_reached_14993_new_15034 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_14992_prev_15022, 0), ))
                            __D_reached_14993_merged_15035 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_frontier_14992_prev_15022, 0), ))
                            _count_15012 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_15015 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(_D_reached_14993, glam_args)
                            (__D_frontier_14992_prev_15022, __D_frontier_14992_prev_15024, __D_reached_14993_last_15026, __G_H_14999_nonfill_15041, __G_L_14996_nonfill_15036, _D_frontier_14992, _D_reached_14993, _G_H_14999, _G_L_14996, _bucket_15010, _condition_15015, _delta_14990, _hi_15014, _lo_15013, _start_14991, D, ) = kernel_cb8ec4fd90f446e49d568264df8f5ab6(__D_frontier_14992_prev_15022, _D_frontier_14992, __G_L_14996_nonfill_15036, _G_L_14996, _D_reached_14993, _lo_15013, _hi_15014, D, __D_frontier_14992_prev_15024, __D_reached_14993_last_15026, __G_H_14999_nonfill_15041, _G_H_14999, _bucket_15010, _delta_14990, _start_14991, _active_15023, _active_result_15037, __D_reached_14993_new_15034, __D_reached_14993_merged_15035, _count_15012, _condition_15015, finch_size(__D_frontier_14992_prev_15022, 0), finch_size(_D_frontier_14992, 0), finch_size(__G_L_14996_nonfill_15036, 1), finch_size(_active_15023, 0), finch_size(_active_result_15037, 0), finch_size(__D_reached_14993_merged_15035, 0))
                            __D_reached_14993_new_15034 = glam_release!(__D_reached_14993_new_15034, glam_args)
                            _active_15023 = glam_release!(_active_15023, glam_args)
                            _active_result_15037 = glam_release!(_active_result_15037, glam_args)
                            _count_15012 = glam_release!(_count_15012, glam_args)
                        end
                        _condition_15015 = glam_release!(_condition_15015, glam_args)
                        break
                    end
                    _condition_15015 = glam_release!(_condition_15015, glam_args)
                    _D_frontier_14992 = glam_release!(_D_frontier_14992, glam_args)
                    _D_frontier_14992 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _active_15025 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                    _active_result_15042 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
                    __D_reached_14993_new_15039 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    __D_reached_14993_merged_15040 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _remaining_15011 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_15016 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(__D_reached_14993_last_15026, glam_args)
                    (__D_frontier_14992_prev_15024, __D_reached_14993_last_15026, __G_H_14999_nonfill_15041, __G_L_14996_nonfill_15036, _G_H_14999, _G_L_14996, _bucket_15010, _condition_15016, _delta_14990, _start_14991, D, ) = kernel_3cce3f9bef6f44a1bbb7410339eb81be(D, _lo_15013, _hi_15014, __D_frontier_14992_prev_15024, __G_H_14999_nonfill_15041, _G_H_14999, __D_reached_14993_last_15026, _bucket_15010, _start_14991, _delta_14990, __G_L_14996_nonfill_15036, _G_L_14996, _D_frontier_14992, _active_15025, _active_result_15042, __D_reached_14993_new_15039, __D_reached_14993_merged_15040, _remaining_15011, _condition_15016, finch_size(D, 0), finch_size(__D_frontier_14992_prev_15024, 0), finch_size(__G_H_14999_nonfill_15041, 1), finch_size(_D_frontier_14992, 0), finch_size(_active_15025, 0), finch_size(_active_result_15042, 0), finch_size(__D_reached_14993_merged_15040, 0))
                    __D_reached_14993_new_15039 = glam_release!(__D_reached_14993_new_15039, glam_args)
                    _D_frontier_14992 = glam_release!(_D_frontier_14992, glam_args)
                    _active_15025 = glam_release!(_active_15025, glam_args)
                    _active_result_15042 = glam_release!(_active_result_15042, glam_args)
                    _hi_15014 = glam_release!(_hi_15014, glam_args)
                    _lo_15013 = glam_release!(_lo_15013, glam_args)
                    _remaining_15011 = glam_release!(_remaining_15011, glam_args)
                end
                _condition_15016 = glam_release!(_condition_15016, glam_args)
                break
            end
            _condition_15016 = glam_release!(_condition_15016, glam_args)
            _G_H_14999 = glam_release!(_G_H_14999, glam_args)
            _G_L_14996 = glam_release!(_G_L_14996, glam_args)
            _bucket_15010 = glam_release!(_bucket_15010, glam_args)
            _delta_14990 = glam_release!(_delta_14990, glam_args)
            _start_14991 = glam_release!(_start_14991, glam_args)
        end
    else
        _condition_15019 = glam_release!(_condition_15019, glam_args)
        _changed_15057 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_15057, D, G, ) = kernel_3250bd584b3d44aeaea12e01e599c1c7(D, G, _changed_15057)
        while _changed_15057[]
            _changed_15057 = glam_release!(_changed_15057, glam_args)
            _D_prev_15027 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), ))
            _changed_15050 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_prev_15027, _changed_15050, D, G, ) = kernel_cbe66d6c6ffc450593ac3cdf44662131(D, G, _D_prev_15027, D_new, _changed_15050, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            D_new = glam_release!(D_new, glam_args)
            while _changed_15050[]
                _changed_15050 = glam_release!(_changed_15050, glam_args)
                __D_prev_15027_prev_15051 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(_D_prev_15027, 0), ))
                _active_15028 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_15027, 0), ))
                D_new = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(_D_prev_15027, 0), ))
                __D_prev_15027_changed_15053 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_changed_15056 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_15050 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_prev_15027, _changed_15050, D, G, ) = kernel_69c44ff891f0497493f2d3047131970d(_D_prev_15027, D, G, __D_prev_15027_prev_15051, _active_15028, D_new, __D_prev_15027_changed_15053, _D_changed_15056, _changed_15050, finch_size(_D_prev_15027, 0), finch_size(D, 0), finch_size(G, 1), finch_size(_active_15028, 0), finch_size(D_new, 0))
                __D_prev_15027_changed_15053 = glam_release!(__D_prev_15027_changed_15053, glam_args)
                __D_prev_15027_prev_15051 = glam_release!(__D_prev_15027_prev_15051, glam_args)
                _D_changed_15056 = glam_release!(_D_changed_15056, glam_args)
                _active_15028 = glam_release!(_active_15028, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_15050 = glam_release!(_changed_15050, glam_args)
            break
        end
        _changed_15057 = glam_release!(_changed_15057, glam_args)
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
