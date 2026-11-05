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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#15996 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#15996, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_f712bec0009e4f94b21c5aa714e3641d(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#16032 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16033 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#16033, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_7823c55e2cd245db992e75ce906a563a(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#16002 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#15998, #init_arg#16002, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
    Finch.@finch_kernel function kernel_d6263dc5dd14414fb3414b18480b5d4e(v0,v1,v2,v3,v4,v5)
        v2 .= 0.0
        v2[] <<Finch.initwrite(0.0)>>= 2.0
        v3 .= Inf
        for v8 = 1:v5
            v3[] <<min>>= v0[v8]
        end
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v4,v3,v0,v1
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#16010 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16031 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16000, #condition#16031, #delta#15998, #start#15999, D, G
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
    Finch.@finch_kernel function kernel_efcb77c51aae441ba2109700814b620f(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16012 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16019 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16040 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#16011, #condition#16019, #delta#15998, #init_arg#16040, #start#15999, D, G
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
    Finch.@finch_kernel function kernel_1027c8ea4e8042879d87f074c622bf03(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= 0
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v5,v7,v1,v8,v2,v3,v4
    end
end)

# block kernel 5
# arguments: #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16013 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16018 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16000, #active#16034, #bucket#16011, #condition#16018, #delta#15998, #hi#16015, #lo#16014, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_6063dabe81ad454c8981ea0c998f2789(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v8 .= Inf
        for v16 = 1:v11
            v8[v16] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v16] >= v6[]),(v3[v16] < v7[])),v3[v16],Inf)
        end
        v9 .= 0
        for v17 = 1:v15
            v9[] += !isequal(v8[v17],Inf)
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v8,v4,v1,v10,v2,v7,v6,v0,v3,v5
    end
end)

# block kernel 6
# arguments: #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16016 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16013 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16018 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16046 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#16000, #D_bucket_prev#16001, #active#16034, #bucket#16011, #condition#16018, #delta#15998, #hi#16015, #init_arg#16046, #lo#16014, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = 1
        v16 = 1
        v17 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_5fc4208eb2914c7389ac0158babfbd5c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v17,v19,v20)
        v10 .= Inf
        for v21 = 1:v19
            if !isequal(v9[v21],Inf)
                for v22 = 1:v16
                    if !isequal((v9[v21] + v1[v22,v21]),Inf)
                        v10[v22] <<min>>= (v9[v21] + v1[v22,v21])
                    end
                end
            end
        end
        for v23 = 1:v20
            v2[v23] <<min>>= v10[v23]
        end
        v0 .= Inf
        for v24 = 1:v17
            v0[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v24] >= v3[]),(v2[v24] < v4[])),v2[v24],Inf)
        end
        v11 .= 0
        for v25 = 1:v14
            v11[] += !isequal(v0[v25],v9[v25])
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        return v0,v9,v5,v6,v12,v7,v4,v13,v3,v8,v2,v1
    end
end)

# block kernel 7
# arguments: ##active#16034_alt#16045 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16018 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16034_in_dense#16047 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16034_alt#16045, ##active#16034_in_dense#16047, #D_bucket#16000, #D_bucket_prev#16001, #active#16034, #bucket#16011, #condition#16018, #delta#15998, #hi#16015, #lo#16014, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6b9fd2d9de084c1780ae7ce1a14cc00f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 8
# arguments: #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16034_alt#16045 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16034_in_dense#16047 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16016 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16013 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16018 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16034_alt#16045, ##active#16034_in_dense#16047, #D_bucket#16000, #D_bucket_prev#16001, #active#16034, #bucket#16011, #condition#16018, #delta#15998, #hi#16015, #lo#16014, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v18 = 1
        v19 = 1
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_5f5f19e60ed34909ae90c6ef3406e61a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v19,v21,v22)
        v11 .= Inf
        for v23 = 1:v15
            v11[v23] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v23],v1[v23]),v1[v23],Inf)
        end
        for v24 = 1:v21
            if !isequal(v11[v24],Inf)
                v0[v24] := v1[v24]
            end
        end
        v12 .= Inf
        for v25 = 1:v21
            if !isequal(v11[v25],Inf)
                for v26 = 1:v18
                    if !isequal((v11[v25] + v2[v26,v25]),Inf)
                        v12[v26] <<min>>= (v11[v25] + v2[v26,v25])
                    end
                end
            end
        end
        for v27 = 1:v22
            v3[v27] <<min>>= v12[v27]
        end
        v1 .= Inf
        for v28 = 1:v19
            v1[v28] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v28] >= v4[]),(v3[v28] < v5[])),v3[v28],Inf)
        end
        v13 .= 0
        for v29 = 1:v16
            v13[] += !isequal(v1[v29],v0[v29])
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v6,v7,v1,v0,v11,v8,v14,v9,v5,v4,v10,v3,v2
    end
end)

# block kernel 9
# arguments: #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16034_alt#16045 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16034_nnz#16050 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16034_use_dense#16048 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16034_to_sparse#16049 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16034_alt#16045, ##active#16034_to_sparse#16049, ##active#16034_use_dense#16048, #D_bucket#16000, #D_bucket_prev#16001, #active#16034, #bucket#16011, #delta#15998, #hi#16015, #lo#16014, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_85b2977df2fa4016ba08c159355acc91(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        v10 .= Inf
        for v21 = 1:v14
            v10[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
        end
        v11 .= 0
        for v22 = 1:v20
            v11[] += !isequal(v10[v22],Inf)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v13,v12,v1,v0,v10,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 10
# arguments: #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16034_use_dense#16048 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16034_alt#16045 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16034_alt#16045, ##active#16034_use_dense#16048, #D_bucket#16000, #D_bucket_prev#16001, #active#16034, #bucket#16011, #delta#15998, #hi#16015, #lo#16014, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_6ea0842810b7421dbaddb5736407cff0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v19 = 1:v12
            if !isequal(v0[v19],Inf)
                v11[v19] <<Finch.initwrite(Inf)>>= v0[v19]
            end
        end
        return v11,v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 11
# arguments: #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16034_alt#16045 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16034_alt#16045, #D_bucket#16000, #D_bucket_prev#16001, #active#16034, #bucket#16011, #delta#15998, #hi#16015, #lo#16014, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_34e5161bc5264277b1dbe55abf480b8d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v18 = 1:v11
            if !isequal(ifelse(!isequal(v0[v18],v1[v18]),v1[v18],Inf),Inf)
                v10[v18] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v18],v1[v18]),v1[v18],Inf)
            end
        end
        return v10,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 12
# arguments: ##active#16034_stored#16051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16034_alt#16045 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16034_use_dense#16048 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16034_alt#16045, ##active#16034_use_dense#16048, #D_bucket#16000, #D_bucket_prev#16001, #active#16034, #bucket#16011, #delta#15998, #hi#16015, #lo#16014, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bacb204222914c079accf7c9ccaf76fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 13
# arguments: ##active#16034_alt#16045 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16034_use_dense#16048 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16034_alt#16045, ##active#16034_use_dense#16048, #D_bucket#16000, #D_bucket_prev#16001, #active#16034, #bucket#16011, #delta#15998, #hi#16015, #lo#16014, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_c5f29da2cdfe45d4a9e53a7b4fcb71f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v19 = 1:v12
            v11[v19] <<Finch.initwrite(Inf)>>= v0[v19]
        end
        return v0,v1,v2,v3,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 14
# arguments: ##active#16034_use_dense#16048 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16034_alt#16045 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16034_in_dense#16047 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16034_alt#16045, ##active#16034_in_dense#16047, ##active#16034_use_dense#16048, #D_bucket#16000, #D_bucket_prev#16001, #active#16034, #bucket#16011, #delta#15998, #hi#16015, #lo#16014, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_dd16fc629e3541c8af37d7a8f11a9f44(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 15
# arguments: #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16034_alt#16045 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16034_in_dense#16047 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16016 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16034_alt#16045, ##active#16034_in_dense#16047, #D_bucket_prev#16001, #D_reached#16016, #active#16034, #bucket#16011, #delta#15998, #hi#16015, #lo#16014, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_a825fb2ba8924e3493d7dcc563da47a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
        for v21 = 1:v13
            if !isequal(v0[v21],Inf)
                v2[v21] := v1[v21]
            end
        end
        v12 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                for v23 = 1:v17
                    if !isequal((v0[v22] + v3[v23,v22]),Inf)
                        v12[v23] <<min>>= (v0[v22] + v3[v23,v22])
                    end
                end
            end
        end
        return v4,v5,v2,v12,v0,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 16
# arguments: ##active#16034_alt#16045 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16034_in_dense#16047 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16016 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16034_alt#16045, ##active#16034_in_dense#16047, #D_bucket_prev#16001, #D_reached#16016, #active#16034, #bucket#16011, #delta#15998, #hi#16015, #lo#16014, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_91d538df372544dcab4372fbf80a5c63(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
        for v21 = 1:v13
            if !isequal(v0[v21],Inf)
                v2[v21] := v1[v21]
            end
        end
        v12 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                for v23 = 1:v17
                    if !isequal((v0[v22] + v3[v23,v22]),Inf)
                        v12[v23] <<min>>= (v0[v22] + v3[v23,v22])
                    end
                end
            end
        end
        return v0,v4,v2,v12,v5,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16016 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16034_alt#16045 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16034_in_dense#16047 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16013 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16018 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16034_alt#16045, ##active#16034_in_dense#16047, #D_bucket#16000, #D_bucket_prev#16001, #active#16034, #bucket#16011, #condition#16018, #delta#15998, #hi#16015, #lo#16014, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_e6ad844942c4435a9ec0edf7c156be97(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22)
        for v23 = 1:v16
            v0[v23] <<min>>= v1[v23]
        end
        v12 .= Inf
        for v24 = 1:v15
            v12[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v24] >= v2[]),(v0[v24] < v3[])),v0[v24],Inf)
        end
        v13 .= 0
        for v25 = 1:v22
            v13[] += !isequal(v12[v25],v4[v25])
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v5,v6,v12,v4,v7,v8,v14,v9,v3,v2,v10,v0,v11
    end
end)

# block kernel 18
# arguments: ##active#16034_in_dense#16047 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16034_alt#16045 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16034_in_alt#16052 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16034_alt#16045, ##active#16034_in_alt#16052, #active#16034, #bucket#16011, #delta#15998, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e150786999ac4584a9dacd5cd84236ee(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 19
# arguments: ##active#16034_alt#16045 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #active#16034, #bucket#16011, #delta#15998, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_df874520fb894cc0a7fdbbd79df292ee(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v12 = 1:v7
            v6[v12] <<Finch.initwrite(Inf)>>= v0[v12]
        end
        return v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 20
# arguments: #bucket#16011 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16034 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#16012 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16019 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #active#16034, #bucket#16011, #condition#16019, #delta#15998, #start#15999, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
    Finch.@finch_kernel function kernel_18b40698c0fa46e7b3ce3e4215c2bb4c(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v0[] += 1
        v6 .= 0
        for v12 = 1:v8
            v6[] += Finch.and((v1[v12] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v12],Inf))
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v4,v0,v7,v3,v2,v1,v5
    end
end)

# block kernel 21
# arguments: #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16021 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16030 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#16007, #G_L#16004, #bucket#16020, #condition#16030, #delta#15998, #start#15999, D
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
    Finch.@finch_kernel function kernel_deea2accf15e4c16a50fe399c09397e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 22
# arguments: #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16022 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16000, #G_H#16007, #G_L#16004, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_c8fcb179d3814935985f7bb2a9e11a24(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v7 .= 0.0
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

# block kernel 23
# arguments: #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16042 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #bucket#16020, #delta#15998, #hi#16024, #init_arg#16042, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_3ec6864cd9d64dc7a78857855fb05979(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        for v18 = 1:v11
            v9[v18] <<Finch.initwrite(Inf)>>= v0[v18]
        end
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v0,v9,v1,v2,v3,v4,v5,v10,v6,v7,v8
    end
end)

# block kernel 24
# arguments: #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16022 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16054 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #init_arg#16054, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_b28a9607e8f94a86b47f1a4adc6d1ea0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v23)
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
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= finch_size(v6,0)
        return v0,v5,v7,v1,v8,v13,v9,v4,v14,v3,v10,v2
    end
end)

# block kernel 25
# arguments: ##active#16035_alt#16053 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16055 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16035_alt#16053, ##active#16035_in_dense#16055, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_25bcfca4be514d159755506443d21ab5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 26
# arguments: #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16035_alt#16053 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16055 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16022 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16035_alt#16053, ##active#16035_in_dense#16055, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_8e231d2a4c1a43a2a8e5e627de1f7a9d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v24,v25)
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

# block kernel 27
# arguments: #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16053 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_nnz#16058 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16035_use_dense#16056 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16035_to_sparse#16057 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16035_alt#16053, ##active#16035_to_sparse#16057, ##active#16035_use_dense#16056, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_3fb6dd16bebb4fd59952e988929ae776(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
        v11 .= Inf
        for v24 = 1:v15
            v11[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24],v1[v24]),v1[v24],Inf)
        end
        v12 .= 0
        for v25 = 1:v23
            v12[] += !isequal(v11[v25],Inf)
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > (0.1 * finch_size(v11,0)))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v2,v14,v13,v1,v0,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 28
# arguments: #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_use_dense#16056 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16053 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16035_alt#16053, ##active#16035_use_dense#16056, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_e050fb9f603840ce975eeb9e918949d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
            end
        end
        return v12,v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 29
# arguments: #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16053 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16035_alt#16053, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_99ee0f895310466aab74d2df2d7e8b82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v21 = 1:v12
            if !isequal(ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf),Inf)
                v11[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
            end
        end
        return v11,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 30
# arguments: ##active#16035_stored#16059 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16035_alt#16053 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_use_dense#16056 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16035_alt#16053, ##active#16035_use_dense#16056, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_1bfd73910dae43d2b607424242b975a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 31
# arguments: ##active#16035_alt#16053 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16035_use_dense#16056 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16035_alt#16053, ##active#16035_use_dense#16056, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_9fef2552f5f343fda948e7e40ed78b14(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v0,v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 32
# arguments: ##active#16035_use_dense#16056 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16035_alt#16053 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16055 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16035_alt#16053, ##active#16035_in_dense#16055, ##active#16035_use_dense#16056, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_2aba565ef2a54471a5a34f4ba76fd965(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 33
# arguments: #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16035_alt#16053 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16055 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16035_alt#16053, ##active#16035_in_dense#16055, #D_bucket_prev#16001, #D_reached#16025, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_456b4e6d55744817b2cd2dded0c5ca21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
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

# block kernel 34
# arguments: ##active#16035_alt#16053 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16035_in_dense#16055 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#16035_alt#16053, ##active#16035_in_dense#16055, #D_bucket_prev#16001, #D_reached#16025, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_ef02b84b5c2a4b97be3503cece240225(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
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

# block kernel 35
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16053 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16055 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16022 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16035_alt#16053, ##active#16035_in_dense#16055, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_cbaaf42a0448428a8d875a6f193c8d58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v25)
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

# block kernel 36
# arguments: ##active#16035_in_dense#16055 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_alt#16060 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16035_in_alt#16060, #G_H#16007, #G_L#16004, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_135778392eae4e969b9df3b5e8e5365f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 37
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16043 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16000_prev#16036, #D_bucket#16000, #G_H#16007, #G_L#16004, #bucket#16020, #delta#15998, #init_arg#16043, #start#15999, D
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
    Finch.@finch_kernel function kernel_7bfcf9e61c9f4993a47f9c35a0da1248(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v8 .= Inf
        for v18 = 1:v11
            v8[v18] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v18] >= v1[]),(v0[v18] < v2[])),v0[v18],Inf)
        end
        v9 .= Inf
        for v19 = 1:v16
            v9[v19] <<Finch.initwrite(Inf)>>= v8[v19]
        end
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v8,0)
        return v9,v8,v3,v4,v5,v6,v10,v7,v0
    end
end)

# block kernel 38
# arguments: #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16027 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#16021 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16030 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16041 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16000_prev#16036, #G_H#16007, #G_L#16004, #active#16037, #bucket#16020, #condition#16030, #delta#15998, #init_arg#16041, #start#15999, D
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
    Finch.@finch_kernel function kernel_8ba0208820b44deba70ea1037f3bd48a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v21)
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
        v12 .= 0
        v12[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v6,v1,v7,v8,v3,v11,v5,v12,v4,v2
    end
end)

# block kernel 39
# arguments: #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16030 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16070 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16000_prev#16036, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #condition#16030, #delta#15998, #init_arg#16070, #start#15999, D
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
    Finch.@finch_kernel function kernel_07adea94545b41e886e5a52cc0797aae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 40
# arguments: ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16030 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #condition#16030, #delta#15998, #start#15999, D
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
    Finch.@finch_kernel function kernel_0ae0d7ab0bc0458594c37c3691b4cfdd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 41
# arguments: #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16022 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_2953f68429bf4156a0974cb70dbe2099(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v11 .= 0.0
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

# block kernel 42
# arguments: #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16022 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16062 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #init_arg#16062, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_8aabfeab037041fda9a4f40bede80074(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v21,v27,v28)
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
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        return v6,v7,v8,v0,v13,v9,v1,v5,v10,v16,v11,v4,v17,v3,v12,v2
    end
end)

# block kernel 43
# arguments: ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16063 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_in_dense#16063, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_413be11b07e54844909e38548e15380a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 44
# arguments: #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16063 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16022 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_in_dense#16063, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_bbe22a87e5584894bee0c2c5c95fa217(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v29,v30)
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

# block kernel 45
# arguments: #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_nnz#16066 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16035_use_dense#16064 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16035_to_sparse#16065 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_to_sparse#16065, ##active#16035_use_dense#16064, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_0f0cd01b99d641aab2c3f42b18da410e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v28)
        v14 .= Inf
        for v29 = 1:v18
            v14[v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v29],v1[v29]),v1[v29],Inf)
        end
        v15 .= 0
        for v30 = 1:v28
            v15[] += !isequal(v14[v30],Inf)
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > (0.1 * finch_size(v14,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v17,v16,v4,v5,v1,v0,v6,v7,v14,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 46
# arguments: #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_use_dense#16064 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_use_dense#16064, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_0b4ab0311fb94b02a4eb7d14e7591aa7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v27 = 1:v16
            if !isequal(v0[v27],Inf)
                v15[v27] <<Finch.initwrite(Inf)>>= v0[v27]
            end
        end
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 47
# arguments: #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_21c6a999f30c45759b6d5feeed7cb783(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= Inf
        for v26 = 1:v15
            if !isequal(ifelse(!isequal(v0[v26],v1[v26]),v1[v26],Inf),Inf)
                v14[v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v26],v1[v26]),v1[v26],Inf)
            end
        end
        return v2,v14,v3,v4,v1,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 48
# arguments: ##active#16035_stored#16067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_use_dense#16064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_use_dense#16064, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_4cb42f6abcfe4262bddfe539345598c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 49
# arguments: ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_use_dense#16064 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_use_dense#16064, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_daaf3a7564e34c38a9d3e1d75a9bbdb3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v27 = 1:v16
            v15[v27] <<Finch.initwrite(Inf)>>= v0[v27]
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 50
# arguments: ##active#16035_use_dense#16064 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16063 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_in_dense#16063, ##active#16035_use_dense#16064, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_8dd5aa9c81b74feda8c63a4a8b3eca4c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 51
# arguments: #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16063 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_in_dense#16063, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket_prev#16001, #D_reached#16025, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_244b32e0fa954dc2ac0361c20ff9baf9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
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

# block kernel 52
# arguments: ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16063 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_in_dense#16063, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket_prev#16001, #D_reached#16025, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_ffe1d0ebce254a4cabe5b41e2b526768(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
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

# block kernel 53
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16063 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16022 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_in_dense#16063, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_519f0500c5394b0fa88509ba8245ebf8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v30)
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

# block kernel 54
# arguments: ##active#16035_in_dense#16063 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_alt#16068 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_in_alt#16068, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_8e66100e776c46df8c882781fad499fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 55
# arguments: ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #G_H#16007, #G_L#16004, #active#16035, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_6e8986ea881248f7be4529c5613ef2fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 56
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16027 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#16021 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16030 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #condition#16030, #delta#15998, #start#15999, D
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
    Finch.@finch_kernel function kernel_1788cdd59fc840048caf0bea3ad23417(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v26,v27)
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

# block kernel 57
# arguments: #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16022 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_b3bfcd4a299d4a51bf1b5f196527d387(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v25)
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v12 .= 0.0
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

# block kernel 58
# arguments: #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16022 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#16062 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #init_arg#16062, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_81a030b0a89d49798b4794990609d7dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v22,v29,v30)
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
        v18 .= 0
        v18[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        return v6,v7,v8,v0,v14,v9,v1,v5,v10,v11,v17,v12,v4,v18,v3,v13,v2
    end
end)

# block kernel 59
# arguments: ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16063 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_in_dense#16063, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_47796b54e4704c9cab94b8d21cf5a4c5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= true
        return v0,v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 60
# arguments: #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16063 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16022 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_in_dense#16063, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_01d6a0502ff04927801f898fd09fae72(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v24,v31,v32)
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

# block kernel 61
# arguments: #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_nnz#16066 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16035_use_dense#16064 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16035_to_sparse#16065 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_to_sparse#16065, ##active#16035_use_dense#16064, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_ba297c4722d7433e9db8bf1706fdb158(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30)
        v15 .= Inf
        for v31 = 1:v19
            v15[v31] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31],v1[v31]),v1[v31],Inf)
        end
        v16 .= 0
        for v32 = 1:v30
            v16[] += !isequal(v15[v32],Inf)
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * finch_size(v15,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v18,v17,v4,v5,v1,v0,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 62
# arguments: #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_use_dense#16064 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_use_dense#16064, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_a1063e6e54df48638235cc99efbd81d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v29 = 1:v17
            if !isequal(v0[v29],Inf)
                v16[v29] <<Finch.initwrite(Inf)>>= v0[v29]
            end
        end
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 63
# arguments: #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_574b9f98690d476c9c62f07a0090d118(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v28 = 1:v16
            if !isequal(ifelse(!isequal(v0[v28],v1[v28]),v1[v28],Inf),Inf)
                v15[v28] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v28],v1[v28]),v1[v28],Inf)
            end
        end
        return v2,v15,v3,v4,v1,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 64
# arguments: ##active#16035_stored#16067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_use_dense#16064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_use_dense#16064, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_2370430d7b2e4e71b6e945492b81481a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 65
# arguments: ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_use_dense#16064 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_use_dense#16064, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_411970e372664b72af95127db588d340(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v29 = 1:v17
            v16[v29] <<Finch.initwrite(Inf)>>= v0[v29]
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 66
# arguments: ##active#16035_use_dense#16064 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16063 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_in_dense#16063, ##active#16035_use_dense#16064, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_87d1514c8c964eb08b87d68f031082c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 67
# arguments: #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16063 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_in_dense#16063, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket_prev#16001, #D_reached#16025, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_6ff7b6fe071341cbbafdd4d7aec70855(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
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

# block kernel 68
# arguments: ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16063 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_in_dense#16063, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket_prev#16001, #D_reached#16025, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_3563efe95e2f4d28b5940575fd5cd113(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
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

# block kernel 69
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16001 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_dense#16063 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16022 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16029 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_in_dense#16063, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #D_bucket_prev#16001, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #condition#16029, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_d39b910033d64177ae8588131729b10b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v32)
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

# block kernel 70
# arguments: ##active#16035_in_dense#16063 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16035_in_alt#16068 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16035_alt#16061, ##active#16035_in_alt#16068, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_14812b2e6ee94573af4006c1245c937f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 71
# arguments: ##active#16035_alt#16061 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #hi#16024, #lo#16023, #start#15999, D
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
    Finch.@finch_kernel function kernel_f80c857caa8d49ae89464edf367bba02(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(Inf)>>= v0[v24]
        end
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 72
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_bucket#16000, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #start#15999, D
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
    Finch.@finch_kernel function kernel_53a9ced84f184cc2b888640d813c94a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            v13[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v24] >= v1[]),(v0[v24] < v2[])),v0[v24],Inf)
        end
        return v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v0
    end
end)

# block kernel 73
# arguments: ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_nnz#16074 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16037_use_dense#16072 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16037_to_sparse#16073 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_to_sparse#16073, ##active#16037_use_dense#16072, #D_bucket#16000, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #start#15999, D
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
    Finch.@finch_kernel function kernel_b1d265c92fb2471a83fb44984637ef4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v23)
        v10 .= Inf
        for v24 = 1:v14
            v10[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24],v1[v24]),v1[v24],Inf)
        end
        v11 .= 0
        for v25 = 1:v23
            v11[] += !isequal(v10[v25],Inf)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * finch_size(v10,0)))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v0,v2,v13,v12,v1,v3,v4,v5,v10,v6,v7,v8,v9
    end
end)

# block kernel 74
# arguments: #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_use_dense#16072 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_use_dense#16072, #D_bucket#16000, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #start#15999, D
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
    Finch.@finch_kernel function kernel_8557ac9ac75d4f6da08ed351226603cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v22 = 1:v12
            if !isequal(v0[v22],Inf)
                v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
            end
        end
        return v1,v11,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10
    end
end)

# block kernel 75
# arguments: ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, #D_bucket#16000, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #start#15999, D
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
    Finch.@finch_kernel function kernel_1ba4832bceed43b699e165905456ebf6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v21 = 1:v11
            if !isequal(ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf),Inf)
                v10[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
            end
        end
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 76
# arguments: ##active#16037_stored#16075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_use_dense#16072 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_use_dense#16072, #D_bucket#16000, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #start#15999, D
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
    Finch.@finch_kernel function kernel_dbdc4ba18e7e4a599c6887ecb31c33b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 77
# arguments: ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_use_dense#16072 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_use_dense#16072, #D_bucket#16000, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #start#15999, D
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
    Finch.@finch_kernel function kernel_f6a45184e89f4f1c8bbcfc0a3d9c669f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v22 = 1:v12
            v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v0,v2,v3,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 78
# arguments: ##active#16037_use_dense#16072 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_in_dense#16071, ##active#16037_use_dense#16072, #D_bucket#16000, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #start#15999, D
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
    Finch.@finch_kernel function kernel_5bb2279beb7a4b7fa2df5fcca18c27a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 79
# arguments: #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16027 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_reached_heavy#16027, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #start#15999, D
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
    Finch.@finch_kernel function kernel_d85137f04d9e4be588d0b47f26f094b7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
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

# block kernel 80
# arguments: ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#16000 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16027 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #D_reached_heavy#16027, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #delta#15998, #start#15999, D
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
    Finch.@finch_kernel function kernel_ca78cc7d25294f8b851bda24f57346f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17)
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

# block kernel 81
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16027 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#16020 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#15999 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#15998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#16000_prev#16036 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_alt#16069 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#16007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16004 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16035 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16037 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#16021 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16030 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#16000_prev#16036, ##active#16037_alt#16069, ##active#16037_in_dense#16071, #G_H#16007, #G_L#16004, #active#16035, #active#16037, #bucket#16020, #condition#16030, #delta#15998, #start#15999, D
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
    Finch.@finch_kernel function kernel_24bdcdb4f1964d77a8950396a205c5b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

# block kernel 82
# arguments: ##active#16037_in_dense#16071 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16037_in_alt#16076 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16037_in_alt#16076, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e2204e7a2ef14c6e9dcf54376976d3f8(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 83
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16099 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#16099, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d3e07ac4b0ec4999ba59806f9a3623f9(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 84
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16044 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#16038, #init_arg#16044, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = 1
    Finch.@finch_kernel function kernel_f685a3a5cc0e4953bf50071f86f40486(v0,v1,v2,v3,v4)
        v2 .= Inf
        for v8 = 1:v4
            v2[v8] <<Finch.initwrite(Inf)>>= v0[v8]
        end
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v3,v0,v1
    end
end)

# block kernel 85
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16039 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#16078 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#16038, #init_arg#16078, D, G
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
    Finch.@finch_kernel function kernel_c2cf799502e84957aca8c150ec587e46(v0,v1,v2,v3,v4,v5,v6,v8,v11)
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
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v3,v5,v0,v1
    end
end)

# block kernel 86
# arguments: ##active#16039_alt#16077 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16039_in_dense#16079 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#16092 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16039_alt#16077, ##active#16039_in_dense#16079, #D_prev#16038, #changed#16092, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_779b713ca7bf4e7c843db8b3dcbe0155(v0,v1,v2,v3,v4,v5)
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= true
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 87
# arguments: #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16039_alt#16077 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16039_in_dense#16079 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16039 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#16085 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16039_alt#16077, ##active#16039_in_dense#16079, #D_prev#16038, #active#16039, #changed#16085, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v11 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_924b5b8938a14abd90e0609972ff422f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v11,v13,v14)
        v5 .= Inf
        for v15 = 1:v8
            v5[v15] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v15],v1[v15]),v1[v15],Inf)
        end
        for v16 = 1:v13
            if !isequal(v5[v16],Inf)
                v0[v16] := v1[v16]
            end
        end
        v6 .= Inf
        for v17 = 1:v13
            if !isequal(v5[v17],Inf)
                for v18 = 1:v11
                    v6[v18] <<min>>= (v5[v17] + v2[v18,v17])
                end
            end
        end
        for v19 = 1:v14
            v1[v19] <<min>>= v6[v19]
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v3,v4,v0,v5,v7,v1,v2
    end
end)

# block kernel 88
# arguments: #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16039_alt#16077 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16039_in_dense#16079 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16039 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16038_prev#16086 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#16038_prev#16086, ##active#16039_alt#16077, ##active#16039_in_dense#16079, #D_prev#16038, #active#16039, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_0d04ba3e21574ec5a4c5f61536ab7b0c(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            v6[v14] <<Finch.initwrite(Inf)>>= v0[v14]
        end
        return v6,v1,v2,v0,v3,v4,v5
    end
end)

# block kernel 89
# arguments: #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16038_prev#16086 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16039_alt#16077 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16039 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16039_nnz#16082 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#16039_use_dense#16080 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#16039_to_sparse#16081 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16038_prev#16086, ##active#16039_alt#16077, ##active#16039_to_sparse#16081, ##active#16039_use_dense#16080, #D_prev#16038, #active#16039, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_8ec828afa76d4f519123bf4d413aad29(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        v5 .= Inf
        for v16 = 1:v9
            v5[v16] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v16],v1[v16]),v1[v16],Inf)
        end
        v6 .= 0
        for v17 = 1:v15
            v6[] += !isequal(v5[v17],Inf)
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > (0.1 * finch_size(v5,0)))
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v7[])
        return v2,v3,v8,v7,v0,v5,v1,v4
    end
end)

# block kernel 90
# arguments: #active#16039 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16038_prev#16086 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16039_use_dense#16080 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16039_alt#16077 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#16038_prev#16086, ##active#16039_alt#16077, ##active#16039_use_dense#16080, #D_prev#16038, #active#16039, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = 1
    Finch.@finch_kernel function kernel_bf436a4f9ff240879ae538809c337bad(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            if !isequal(v0[v14],Inf)
                v6[v14] <<Finch.initwrite(Inf)>>= v0[v14]
            end
        end
        return v1,v6,v2,v3,v0,v4,v5
    end
end)

# block kernel 91
# arguments: #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16038_prev#16086 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16039 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16039_alt#16077 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#16038_prev#16086, ##active#16039_alt#16077, #D_prev#16038, #active#16039, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = 1
    Finch.@finch_kernel function kernel_8ee79528b5e64cd496aa46c775db2dc5(v0,v1,v2,v3,v4,v5,v6)
        v5 .= Inf
        for v13 = 1:v6
            if !isequal(ifelse(!isequal(v0[v13],v1[v13]),v1[v13],Inf),Inf)
                v5[v13] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v13],v1[v13]),v1[v13],Inf)
            end
        end
        return v2,v5,v0,v3,v1,v4
    end
end)

# block kernel 92
# arguments: ##active#16039_stored#16083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#16039_alt#16077 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16038_prev#16086 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16039 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16039_use_dense#16080 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16038_prev#16086, ##active#16039_alt#16077, ##active#16039_use_dense#16080, #D_prev#16038, #active#16039, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b92503c09bdf43c59882ac4206228101(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v1,v7,v3,v4,v5,v6
    end
end)

# block kernel 93
# arguments: ##active#16039_alt#16077 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16038_prev#16086 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16039_use_dense#16080 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#16039 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#16038_prev#16086, ##active#16039_alt#16077, ##active#16039_use_dense#16080, #D_prev#16038, #active#16039, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
    Finch.@finch_kernel function kernel_238b0e76e6344a89ad70bae23e6d6bba(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            v6[v14] <<Finch.initwrite(Inf)>>= v0[v14]
        end
        return v1,v0,v2,v3,v6,v4,v5
    end
end)

# block kernel 94
# arguments: ##active#16039_use_dense#16080 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#16038_prev#16086 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16039_alt#16077 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#16039 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#16039_in_dense#16079 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#16038_prev#16086, ##active#16039_alt#16077, ##active#16039_in_dense#16079, ##active#16039_use_dense#16080, #D_prev#16038, #active#16039, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_352499299b8a4f04af19b32656aef699(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v7,v0,v3,v4,v5,v6
    end
end)

# block kernel 95
# arguments: #active#16039 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16038_prev#16086 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16039_alt#16077 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16039_in_dense#16079 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#16038_prev#16086, ##active#16039_alt#16077, ##active#16039_in_dense#16079, #D_prev#16038, #active#16039, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_aa6ddababca9421588c1b1177ff432e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
        for v16 = 1:v8
            if !isequal(v0[v16],Inf)
                v2[v16] := v1[v16]
            end
        end
        v7 .= Inf
        for v17 = 1:v8
            if !isequal(v0[v17],Inf)
                for v18 = 1:v12
                    v7[v18] <<min>>= (v0[v17] + v3[v18,v17])
                end
            end
        end
        return v4,v5,v6,v2,v0,v1,v7,v3
    end
end)

# block kernel 96
# arguments: ##active#16039_alt#16077 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16038_prev#16086 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16039_in_dense#16079 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16039 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#16038_prev#16086, ##active#16039_alt#16077, ##active#16039_in_dense#16079, #D_prev#16038, #active#16039, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_8928540d1b424039a91a1220baeaa387(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
        for v16 = 1:v8
            if !isequal(v0[v16],Inf)
                v2[v16] := v1[v16]
            end
        end
        v7 .= Inf
        for v17 = 1:v8
            if !isequal(v0[v17],Inf)
                for v18 = 1:v12
                    v7[v18] <<min>>= (v0[v17] + v3[v18,v17])
                end
            end
        end
        return v4,v0,v5,v2,v6,v1,v7,v3
    end
end)

# block kernel 97
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16038 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#16038_prev#16086 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16039_alt#16077 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#16039_in_dense#16079 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#16039 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#16038_changed#16088 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#16091 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#16085 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16039_alt#16077, ##active#16039_in_dense#16079, #D_prev#16038, #active#16039, #changed#16085, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_a5521a5adf20480b8c8df43eeba296cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v19 = 1:v12
            v0[v19] <<min>>= v1[v19]
        end
        v8 .= false
        for v20 = 1:v13
            v8[] |= !isequal(v2[v20],v3[v20])
        end
        v9 .= false
        for v21 = 1:v11
            v9[] |= !isequal(v0[v21],v2[v21])
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= Finch.or(v8[],v9[])
        return v4,v5,v2,v6,v10,v0,v7
    end
end)

# block kernel 98
# arguments: ##active#16039_in_dense#16079 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#16039_in_alt#16084 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#16039_in_alt#16084, D
# reuses kernel_e2204e7a2ef14c6e9dcf54376976d3f8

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
    local _init_arg_15996, D, _ok_16032, _condition_16033, _delta_15998, _start_15999, _init_arg_16002, _D_bucket_16000, _ok_16010, _condition_16031, _bucket_16011, _remaining_16012, _condition_16019, _init_arg_16040, _active_16034, _lo_16014, _hi_16015, _count_16013, _condition_16018, _D_bucket_prev_16001, _D_reached_16016, _init_arg_16046, __active_16034_alt_16045, __active_16034_in_dense_16047, __active_16034_nnz_16050, __active_16034_use_dense_16048, __active_16034_to_sparse_16049, __active_16034_stored_16051, __active_16034_in_alt_16052, _G_L_16004, _G_H_16007, _bucket_16020, _remaining_16021, _condition_16030, _lo_16023, _hi_16024, _count_16022, _condition_16029, _init_arg_16042, _active_16035, _D_reached_16025, _init_arg_16054, __active_16035_alt_16053, __active_16035_in_dense_16055, __active_16035_nnz_16058, __active_16035_use_dense_16056, __active_16035_to_sparse_16057, __active_16035_stored_16059, __active_16035_in_alt_16060, __D_bucket_16000_prev_16036, _init_arg_16043, _active_16037, _D_reached_heavy_16027, _init_arg_16041, _init_arg_16070, __active_16037_alt_16069, __active_16037_in_dense_16071, _init_arg_16062, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16035_nnz_16066, __active_16035_use_dense_16064, __active_16035_to_sparse_16065, __active_16035_stored_16067, __active_16035_in_alt_16068, __active_16037_nnz_16074, __active_16037_use_dense_16072, __active_16037_to_sparse_16073, __active_16037_stored_16075, __active_16037_in_alt_16076, _changed_16099, _D_prev_16038, _init_arg_16044, _active_16039, D_new, _init_arg_16078, __active_16039_alt_16077, __active_16039_in_dense_16079, _changed_16092, _changed_16085, __D_prev_16038_prev_16086, __active_16039_nnz_16082, __active_16039_use_dense_16080, __active_16039_to_sparse_16081, __active_16039_stored_16083, __D_prev_16038_changed_16088, _D_changed_16091, __active_16039_in_alt_16084
    glam_args = (G, source, )
    _init_arg_15996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_15996, G, source, ) = kernel_f712bec0009e4f94b21c5aa714e3641d(G, source, _init_arg_15996)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15996[]))), Int(_init_arg_15996[])))
    _init_arg_15996 = glam_release!(_init_arg_15996, glam_args)
    _ok_16032 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_16033 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_16033, D, G, ) = kernel_7823c55e2cd245db992e75ce906a563a(D, source, G, _ok_16032, _condition_16033, finch_size(G, 0), finch_size(G, 1))
    _ok_16032 = glam_release!(_ok_16032, glam_args)
    if _condition_16033[]
        _condition_16033 = glam_release!(_condition_16033, glam_args)
        _delta_15998 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_15999 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_16002 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_15998, _init_arg_16002, _start_15999, D, G, ) = kernel_d6263dc5dd14414fb3414b18480b5d4e(D, G, _delta_15998, _start_15999, _init_arg_16002, finch_size(D, 0))
        _D_bucket_16000 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16002[]))), Int(_init_arg_16002[])))
        _init_arg_16002 = glam_release!(_init_arg_16002, glam_args)
        _ok_16010 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_16031 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_16000, _condition_16031, _delta_15998, _start_15999, D, G, ) = kernel_efcb77c51aae441ba2109700814b620f(G, _delta_15998, _D_bucket_16000, _start_15999, D, _ok_16010, _condition_16031, finch_size(G, 0), finch_size(G, 1))
        _ok_16010 = glam_release!(_ok_16010, glam_args)
        if _condition_16031[]
            _condition_16031 = glam_release!(_condition_16031, glam_args)
            _bucket_16011 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_16012 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_16019 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_16040 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_bucket_16011, _condition_16019, _delta_15998, _init_arg_16040, _start_15999, D, G, ) = kernel_1027c8ea4e8042879d87f074c622bf03(_D_bucket_16000, _delta_15998, _start_15999, D, G, _bucket_16011, _remaining_16012, _condition_16019, _init_arg_16040)
            _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
            _remaining_16012 = glam_release!(_remaining_16012, glam_args)
            _active_16034 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16040[]))), Int(_init_arg_16040[])))
            _init_arg_16040 = glam_release!(_init_arg_16040, glam_args)
            while _condition_16019[]
                _condition_16019 = glam_release!(_condition_16019, glam_args)
                _lo_16014 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16015 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16000 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_16013 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16018 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_16000, _active_16034, _bucket_16011, _condition_16018, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, ) = kernel_6063dabe81ad454c8981ea0c998f2789(_start_15999, _bucket_16011, _delta_15998, D, _active_16034, G, _lo_16014, _hi_16015, _D_bucket_16000, _count_16013, _condition_16018, finch_size(D, 0), finch_size(_D_bucket_16000, 0))
                _count_16013 = glam_release!(_count_16013, glam_args)
                while _condition_16018[]
                    _condition_16018 = glam_release!(_condition_16018, glam_args)
                    _D_bucket_prev_16001 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16000, 0), ))
                    _D_reached_16016 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16000, 0), ))
                    _count_16013 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16018 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_16046 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _D_bucket_prev_16001, _D_bucket_16000 = _D_bucket_16000, _D_bucket_prev_16001
                    (_D_bucket_16000, _D_bucket_prev_16001, _active_16034, _bucket_16011, _condition_16018, _delta_15998, _hi_16015, _init_arg_16046, _lo_16014, _start_15999, D, G, ) = kernel_5fc4208eb2914c7389ac0158babfbd5c(_D_bucket_16000, G, D, _lo_16014, _hi_16015, _active_16034, _bucket_16011, _delta_15998, _start_15999, _D_bucket_prev_16001, _D_reached_16016, _count_16013, _condition_16018, _init_arg_16046, finch_size(_D_bucket_16000, 0), finch_size(G, 1), finch_size(D, 0), finch_size(_D_bucket_prev_16001, 0), finch_size(_D_reached_16016, 0))
                    _D_reached_16016 = glam_release!(_D_reached_16016, glam_args)
                    _count_16013 = glam_release!(_count_16013, glam_args)
                    __active_16034_alt_16045 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16046[]))), Int(_init_arg_16046[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16046[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_16046 = glam_release!(_init_arg_16046, glam_args)
                    __active_16034_in_dense_16047 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16034_alt_16045, __active_16034_in_dense_16047, _D_bucket_16000, _D_bucket_prev_16001, _active_16034, _bucket_16011, _condition_16018, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, ) = kernel_6b9fd2d9de084c1780ae7ce1a14cc00f(__active_16034_alt_16045, _D_bucket_16000, _D_bucket_prev_16001, _active_16034, _bucket_16011, _condition_16018, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, __active_16034_in_dense_16047)
                    while _condition_16018[]
                        _condition_16018 = glam_release!(_condition_16018, glam_args)
                        _active_16034 = glam_release!(_active_16034, glam_args)
                        _active_16034 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16001, 0), ))
                        _D_reached_16016 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16001, 0), ))
                        _count_16013 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16018 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_16034_alt_16045, __active_16034_in_dense_16047, _D_bucket_16000, _D_bucket_prev_16001, _active_16034, _bucket_16011, _condition_16018, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, ) = kernel_5f5f19e60ed34909ae90c6ef3406e61a(_D_bucket_prev_16001, _D_bucket_16000, G, D, _lo_16014, _hi_16015, __active_16034_alt_16045, __active_16034_in_dense_16047, _bucket_16011, _delta_15998, _start_15999, _active_16034, _D_reached_16016, _count_16013, _condition_16018, finch_size(_D_bucket_prev_16001, 0), finch_size(_D_bucket_16000, 0), finch_size(G, 1), finch_size(D, 0), finch_size(_active_16034, 0), finch_size(_D_reached_16016, 0))
                        _D_reached_16016 = glam_release!(_D_reached_16016, glam_args)
                        _count_16013 = glam_release!(_count_16013, glam_args)
                        while _condition_16018[]
                            _condition_16018 = glam_release!(_condition_16018, glam_args)
                            if __active_16034_in_dense_16047[]
                                __active_16034_in_dense_16047 = glam_release!(__active_16034_in_dense_16047, glam_args)
                                _active_16034 = glam_release!(_active_16034, glam_args)
                                _active_16034 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16001, 0), ))
                                __active_16034_nnz_16050 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                __active_16034_use_dense_16048 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_16034_to_sparse_16049 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16034_alt_16045, __active_16034_to_sparse_16049, __active_16034_use_dense_16048, _D_bucket_16000, _D_bucket_prev_16001, _active_16034, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, ) = kernel_85b2977df2fa4016ba08c159355acc91(_D_bucket_prev_16001, _D_bucket_16000, __active_16034_alt_16045, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, _active_16034, __active_16034_nnz_16050, __active_16034_use_dense_16048, __active_16034_to_sparse_16049, finch_size(_D_bucket_prev_16001, 0), finch_size(_active_16034, 0))
                                __active_16034_nnz_16050 = glam_release!(__active_16034_nnz_16050, glam_args)
                                if __active_16034_to_sparse_16049[]
                                    __active_16034_to_sparse_16049 = glam_release!(__active_16034_to_sparse_16049, glam_args)
                                    __active_16034_alt_16045 = glam_release!(__active_16034_alt_16045, glam_args)
                                    __active_16034_alt_16045 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16034, 0), ))
                                    (__active_16034_alt_16045, __active_16034_use_dense_16048, _D_bucket_16000, _D_bucket_prev_16001, _active_16034, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, ) = kernel_6ea0842810b7421dbaddb5736407cff0(_active_16034, __active_16034_use_dense_16048, _D_bucket_16000, _D_bucket_prev_16001, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, __active_16034_alt_16045, finch_size(_active_16034, 0))
                                else
                                    __active_16034_to_sparse_16049 = glam_release!(__active_16034_to_sparse_16049, glam_args)
                                end
                            else
                                __active_16034_in_dense_16047 = glam_release!(__active_16034_in_dense_16047, glam_args)
                                __active_16034_alt_16045 = glam_release!(__active_16034_alt_16045, glam_args)
                                __active_16034_alt_16045 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16001, 0), ))
                                (__active_16034_alt_16045, _D_bucket_16000, _D_bucket_prev_16001, _active_16034, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, ) = kernel_34e5161bc5264277b1dbe55abf480b8d(_D_bucket_prev_16001, _D_bucket_16000, _active_16034, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, __active_16034_alt_16045, finch_size(_D_bucket_prev_16001, 0))
                                __active_16034_stored_16051 = glam_dimension_size(__active_16034_alt_16045, 0)
                                __active_16034_use_dense_16048 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16034_alt_16045, __active_16034_use_dense_16048, _D_bucket_16000, _D_bucket_prev_16001, _active_16034, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, ) = kernel_bacb204222914c079accf7c9ccaf76fc(__active_16034_stored_16051, __active_16034_alt_16045, _D_bucket_16000, _D_bucket_prev_16001, _active_16034, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, __active_16034_use_dense_16048)
                                __active_16034_stored_16051 = glam_release!(__active_16034_stored_16051, glam_args)
                                if __active_16034_use_dense_16048[]
                                    _active_16034 = glam_release!(_active_16034, glam_args)
                                    _active_16034 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16034_alt_16045, 0), ))
                                    (__active_16034_alt_16045, __active_16034_use_dense_16048, _D_bucket_16000, _D_bucket_prev_16001, _active_16034, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, ) = kernel_c5f29da2cdfe45d4a9e53a7b4fcb71f6(__active_16034_alt_16045, __active_16034_use_dense_16048, _D_bucket_16000, _D_bucket_prev_16001, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, _active_16034, finch_size(__active_16034_alt_16045, 0))
                                end
                            end
                            __active_16034_in_dense_16047 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16034_alt_16045, __active_16034_in_dense_16047, __active_16034_use_dense_16048, _D_bucket_16000, _D_bucket_prev_16001, _active_16034, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, ) = kernel_dd16fc629e3541c8af37d7a8f11a9f44(__active_16034_use_dense_16048, __active_16034_alt_16045, _D_bucket_16000, _D_bucket_prev_16001, _active_16034, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, __active_16034_in_dense_16047)
                            if __active_16034_use_dense_16048[]
                                __active_16034_use_dense_16048 = glam_release!(__active_16034_use_dense_16048, glam_args)
                                _D_reached_16016 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                (__active_16034_alt_16045, __active_16034_in_dense_16047, _D_bucket_prev_16001, _D_reached_16016, _active_16034, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, ) = kernel_a825fb2ba8924e3493d7dcc563da47a6(_active_16034, _D_bucket_16000, _D_bucket_prev_16001, G, __active_16034_alt_16045, __active_16034_in_dense_16047, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, _D_reached_16016, finch_size(_active_16034, 0), finch_size(G, 1))
                                _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                            else
                                __active_16034_use_dense_16048 = glam_release!(__active_16034_use_dense_16048, glam_args)
                                _D_reached_16016 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                                (__active_16034_alt_16045, __active_16034_in_dense_16047, _D_bucket_prev_16001, _D_reached_16016, _active_16034, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, ) = kernel_91d538df372544dcab4372fbf80a5c63(__active_16034_alt_16045, _D_bucket_16000, _D_bucket_prev_16001, G, __active_16034_in_dense_16047, _active_16034, _bucket_16011, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, _D_reached_16016, finch_size(__active_16034_alt_16045, 0), finch_size(G, 1))
                                _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                            end
                            _D_bucket_16000 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_16013 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16018 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16034_alt_16045, __active_16034_in_dense_16047, _D_bucket_16000, _D_bucket_prev_16001, _active_16034, _bucket_16011, _condition_16018, _delta_15998, _hi_16015, _lo_16014, _start_15999, D, G, ) = kernel_e6ad844942c4435a9ec0edf7c156be97(D, _D_reached_16016, _lo_16014, _hi_16015, _D_bucket_prev_16001, __active_16034_alt_16045, __active_16034_in_dense_16047, _active_16034, _bucket_16011, _delta_15998, _start_15999, G, _D_bucket_16000, _count_16013, _condition_16018, finch_size(D, 0), finch_size(_D_reached_16016, 0), finch_size(_D_bucket_16000, 0))
                            _D_reached_16016 = glam_release!(_D_reached_16016, glam_args)
                            _count_16013 = glam_release!(_count_16013, glam_args)
                        end
                        _condition_16018 = glam_release!(_condition_16018, glam_args)
                        break
                    end
                    _condition_16018 = glam_release!(_condition_16018, glam_args)
                    __active_16034_in_alt_16052 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16034_alt_16045, __active_16034_in_alt_16052, _active_16034, _bucket_16011, _delta_15998, _start_15999, D, G, ) = kernel_e150786999ac4584a9dacd5cd84236ee(__active_16034_in_dense_16047, __active_16034_alt_16045, _active_16034, _bucket_16011, _delta_15998, _start_15999, D, G, __active_16034_in_alt_16052)
                    __active_16034_in_dense_16047 = glam_release!(__active_16034_in_dense_16047, glam_args)
                    _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                    _D_bucket_prev_16001 = glam_release!(_D_bucket_prev_16001, glam_args)
                    _hi_16015 = glam_release!(_hi_16015, glam_args)
                    _lo_16014 = glam_release!(_lo_16014, glam_args)
                    if __active_16034_in_alt_16052[]
                        __active_16034_in_alt_16052 = glam_release!(__active_16034_in_alt_16052, glam_args)
                        _active_16034 = glam_release!(_active_16034, glam_args)
                        _active_16034 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16034_alt_16045, 0), ))
                        (_active_16034, _bucket_16011, _delta_15998, _start_15999, D, G, ) = kernel_df874520fb894cc0a7fdbbd79df292ee(__active_16034_alt_16045, _bucket_16011, _delta_15998, _start_15999, D, G, _active_16034, finch_size(__active_16034_alt_16045, 0))
                        __active_16034_alt_16045 = glam_release!(__active_16034_alt_16045, glam_args)
                    else
                        __active_16034_in_alt_16052 = glam_release!(__active_16034_in_alt_16052, glam_args)
                        __active_16034_alt_16045 = glam_release!(__active_16034_alt_16045, glam_args)
                    end
                    break
                end
                _condition_16018 = glam_release!(_condition_16018, glam_args)
                _remaining_16012 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16019 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_active_16034, _bucket_16011, _condition_16019, _delta_15998, _start_15999, D, G, ) = kernel_18b40698c0fa46e7b3ce3e4215c2bb4c(_bucket_16011, D, _start_15999, _delta_15998, _active_16034, G, _remaining_16012, _condition_16019, finch_size(D, 0))
                _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                _hi_16015 = glam_release!(_hi_16015, glam_args)
                _lo_16014 = glam_release!(_lo_16014, glam_args)
                _remaining_16012 = glam_release!(_remaining_16012, glam_args)
            end
            _condition_16019 = glam_release!(_condition_16019, glam_args)
            _active_16034 = glam_release!(_active_16034, glam_args)
            _bucket_16011 = glam_release!(_bucket_16011, glam_args)
            _delta_15998 = glam_release!(_delta_15998, glam_args)
            _start_15999 = glam_release!(_start_15999, glam_args)
        else
            _condition_16031 = glam_release!(_condition_16031, glam_args)
            _G_L_16004 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_16007 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_16020 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_16021 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_16030 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_16007, _G_L_16004, _bucket_16020, _condition_16030, _delta_15998, _start_15999, D, ) = kernel_deea2accf15e4c16a50fe399c09397e2(_delta_15998, G, _start_15999, D, _G_L_16004, _G_H_16007, _bucket_16020, _remaining_16021, _condition_16030, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
            _remaining_16021 = glam_release!(_remaining_16021, glam_args)
            while _condition_16030[]
                _condition_16030 = glam_release!(_condition_16030, glam_args)
                _lo_16023 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16024 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16000 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_16022 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_16000, _G_H_16007, _G_L_16004, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_c8fcb179d3814935985f7bb2a9e11a24(_start_15999, _bucket_16020, _delta_15998, D, _G_H_16007, _G_L_16004, _lo_16023, _hi_16024, _D_bucket_16000, _count_16022, _condition_16029, finch_size(D, 0), finch_size(_D_bucket_16000, 0))
                _count_16022 = glam_release!(_count_16022, glam_args)
                while _condition_16029[]
                    _condition_16029 = glam_release!(_condition_16029, glam_args)
                    _D_bucket_prev_16001 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16000, 0), ))
                    _init_arg_16042 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _bucket_16020, _delta_15998, _hi_16024, _init_arg_16042, _lo_16023, _start_15999, D, ) = kernel_3ec6864cd9d64dc7a78857855fb05979(_D_bucket_16000, _G_H_16007, _G_L_16004, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _D_bucket_prev_16001, _init_arg_16042, finch_size(_D_bucket_16000, 0))
                    _active_16035 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16042[]))), Int(_init_arg_16042[])))
                    _init_arg_16042 = glam_release!(_init_arg_16042, glam_args)
                    _D_reached_16025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16000, 0), ))
                    _count_16022 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_16054 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (_D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _init_arg_16054, _lo_16023, _start_15999, D, ) = kernel_b28a9607e8f94a86b47f1a4adc6d1ea0(_D_bucket_16000, _G_L_16004, D, _lo_16023, _hi_16024, _D_bucket_prev_16001, _active_16035, _G_H_16007, _bucket_16020, _delta_15998, _start_15999, _D_reached_16025, _count_16022, _condition_16029, _init_arg_16054, finch_size(_D_bucket_16000, 0), finch_size(_G_L_16004, 1), finch_size(D, 0), finch_size(_D_reached_16025, 0))
                    _D_reached_16025 = glam_release!(_D_reached_16025, glam_args)
                    _active_16035 = glam_release!(_active_16035, glam_args)
                    _count_16022 = glam_release!(_count_16022, glam_args)
                    __active_16035_alt_16053 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16054[]))), Int(_init_arg_16054[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16054[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_16054 = glam_release!(_init_arg_16054, glam_args)
                    __active_16035_in_dense_16055 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16035_alt_16053, __active_16035_in_dense_16055, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_25bcfca4be514d159755506443d21ab5(__active_16035_alt_16053, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_in_dense_16055)
                    while _condition_16029[]
                        _condition_16029 = glam_release!(_condition_16029, glam_args)
                        _active_16035 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16001, 0), ))
                        _D_reached_16025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16001, 0), ))
                        _count_16022 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_16035_alt_16053, __active_16035_in_dense_16055, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_8e231d2a4c1a43a2a8e5e627de1f7a9d(_D_bucket_prev_16001, _D_bucket_16000, _G_L_16004, D, _lo_16023, _hi_16024, __active_16035_alt_16053, __active_16035_in_dense_16055, _G_H_16007, _bucket_16020, _delta_15998, _start_15999, _active_16035, _D_reached_16025, _count_16022, _condition_16029, finch_size(_D_bucket_prev_16001, 0), finch_size(_D_bucket_16000, 0), finch_size(_G_L_16004, 1), finch_size(D, 0), finch_size(_active_16035, 0), finch_size(_D_reached_16025, 0))
                        _D_reached_16025 = glam_release!(_D_reached_16025, glam_args)
                        _count_16022 = glam_release!(_count_16022, glam_args)
                        while _condition_16029[]
                            _condition_16029 = glam_release!(_condition_16029, glam_args)
                            if __active_16035_in_dense_16055[]
                                __active_16035_in_dense_16055 = glam_release!(__active_16035_in_dense_16055, glam_args)
                                _active_16035 = glam_release!(_active_16035, glam_args)
                                _active_16035 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16001, 0), ))
                                __active_16035_nnz_16058 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                __active_16035_use_dense_16056 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_16035_to_sparse_16057 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16035_alt_16053, __active_16035_to_sparse_16057, __active_16035_use_dense_16056, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_3fb6dd16bebb4fd59952e988929ae776(_D_bucket_prev_16001, _D_bucket_16000, __active_16035_alt_16053, _G_H_16007, _G_L_16004, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _active_16035, __active_16035_nnz_16058, __active_16035_use_dense_16056, __active_16035_to_sparse_16057, finch_size(_D_bucket_prev_16001, 0), finch_size(_active_16035, 0))
                                __active_16035_nnz_16058 = glam_release!(__active_16035_nnz_16058, glam_args)
                                if __active_16035_to_sparse_16057[]
                                    __active_16035_to_sparse_16057 = glam_release!(__active_16035_to_sparse_16057, glam_args)
                                    __active_16035_alt_16053 = glam_release!(__active_16035_alt_16053, glam_args)
                                    __active_16035_alt_16053 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16035, 0), ))
                                    (__active_16035_alt_16053, __active_16035_use_dense_16056, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_e050fb9f603840ce975eeb9e918949d5(_active_16035, __active_16035_use_dense_16056, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_alt_16053, finch_size(_active_16035, 0))
                                else
                                    __active_16035_to_sparse_16057 = glam_release!(__active_16035_to_sparse_16057, glam_args)
                                end
                            else
                                __active_16035_in_dense_16055 = glam_release!(__active_16035_in_dense_16055, glam_args)
                                __active_16035_alt_16053 = glam_release!(__active_16035_alt_16053, glam_args)
                                __active_16035_alt_16053 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16001, 0), ))
                                (__active_16035_alt_16053, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_99ee0f895310466aab74d2df2d7e8b82(_D_bucket_prev_16001, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_alt_16053, finch_size(_D_bucket_prev_16001, 0))
                                __active_16035_stored_16059 = glam_dimension_size(__active_16035_alt_16053, 0)
                                __active_16035_use_dense_16056 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_16035_alt_16053, __active_16035_use_dense_16056, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_1bfd73910dae43d2b607424242b975a8(__active_16035_stored_16059, __active_16035_alt_16053, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_use_dense_16056)
                                __active_16035_stored_16059 = glam_release!(__active_16035_stored_16059, glam_args)
                                if __active_16035_use_dense_16056[]
                                    _active_16035 = glam_release!(_active_16035, glam_args)
                                    _active_16035 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16035_alt_16053, 0), ))
                                    (__active_16035_alt_16053, __active_16035_use_dense_16056, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_9fef2552f5f343fda948e7e40ed78b14(__active_16035_alt_16053, __active_16035_use_dense_16056, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _active_16035, finch_size(__active_16035_alt_16053, 0))
                                end
                            end
                            __active_16035_in_dense_16055 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16035_alt_16053, __active_16035_in_dense_16055, __active_16035_use_dense_16056, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_2aba565ef2a54471a5a34f4ba76fd965(__active_16035_use_dense_16056, __active_16035_alt_16053, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_in_dense_16055)
                            if __active_16035_use_dense_16056[]
                                __active_16035_use_dense_16056 = glam_release!(__active_16035_use_dense_16056, glam_args)
                                _D_reached_16025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16004, 1), ))
                                (__active_16035_alt_16053, __active_16035_in_dense_16055, _D_bucket_prev_16001, _D_reached_16025, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_456b4e6d55744817b2cd2dded0c5ca21(_active_16035, _D_bucket_16000, _D_bucket_prev_16001, _G_L_16004, __active_16035_alt_16053, __active_16035_in_dense_16055, _G_H_16007, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _D_reached_16025, finch_size(_active_16035, 0), finch_size(_G_L_16004, 1))
                                _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                            else
                                __active_16035_use_dense_16056 = glam_release!(__active_16035_use_dense_16056, glam_args)
                                _D_reached_16025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16004, 1), ))
                                (__active_16035_alt_16053, __active_16035_in_dense_16055, _D_bucket_prev_16001, _D_reached_16025, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_ef02b84b5c2a4b97be3503cece240225(__active_16035_alt_16053, _D_bucket_16000, _D_bucket_prev_16001, _G_L_16004, __active_16035_in_dense_16055, _G_H_16007, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _D_reached_16025, finch_size(__active_16035_alt_16053, 0), finch_size(_G_L_16004, 1))
                                _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                            end
                            _D_bucket_16000 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _count_16022 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_16035_alt_16053, __active_16035_in_dense_16055, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_cbaaf42a0448428a8d875a6f193c8d58(D, _D_reached_16025, _lo_16023, _hi_16024, _D_bucket_prev_16001, __active_16035_alt_16053, __active_16035_in_dense_16055, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _start_15999, _D_bucket_16000, _count_16022, _condition_16029, finch_size(D, 0), finch_size(_D_reached_16025, 0), finch_size(_D_bucket_16000, 0))
                            _D_reached_16025 = glam_release!(_D_reached_16025, glam_args)
                            _count_16022 = glam_release!(_count_16022, glam_args)
                        end
                        _condition_16029 = glam_release!(_condition_16029, glam_args)
                        break
                    end
                    _condition_16029 = glam_release!(_condition_16029, glam_args)
                    __active_16035_in_alt_16060 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16035_in_alt_16060, _G_H_16007, _G_L_16004, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_135778392eae4e969b9df3b5e8e5365f(__active_16035_in_dense_16055, _G_H_16007, _G_L_16004, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_in_alt_16060)
                    __active_16035_alt_16053 = glam_release!(__active_16035_alt_16053, glam_args)
                    __active_16035_in_dense_16055 = glam_release!(__active_16035_in_dense_16055, glam_args)
                    _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                    _D_bucket_prev_16001 = glam_release!(_D_bucket_prev_16001, glam_args)
                    _active_16035 = glam_release!(_active_16035, glam_args)
                    if __active_16035_in_alt_16060[]
                        __active_16035_in_alt_16060 = glam_release!(__active_16035_in_alt_16060, glam_args)
                    else
                        __active_16035_in_alt_16060 = glam_release!(__active_16035_in_alt_16060, glam_args)
                    end
                    break
                end
                _condition_16029 = glam_release!(_condition_16029, glam_args)
                _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                _D_bucket_16000 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_16000_prev_16036 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _init_arg_16043 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_16000_prev_16036, _D_bucket_16000, _G_H_16007, _G_L_16004, _bucket_16020, _delta_15998, _init_arg_16043, _start_15999, D, ) = kernel_7bfcf9e61c9f4993a47f9c35a0da1248(D, _lo_16023, _hi_16024, _G_H_16007, _G_L_16004, _bucket_16020, _delta_15998, _start_15999, _D_bucket_16000, __D_bucket_16000_prev_16036, _init_arg_16043, finch_size(D, 0), finch_size(_D_bucket_16000, 0))
                _hi_16024 = glam_release!(_hi_16024, glam_args)
                _lo_16023 = glam_release!(_lo_16023, glam_args)
                _active_16037 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16043[]))), Int(_init_arg_16043[])))
                _init_arg_16043 = glam_release!(_init_arg_16043, glam_args)
                _D_reached_heavy_16027 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_16007, 1), ))
                _remaining_16021 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16030 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_16041 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_16000_prev_16036, _G_H_16007, _G_L_16004, _active_16037, _bucket_16020, _condition_16030, _delta_15998, _init_arg_16041, _start_15999, D, ) = kernel_8ba0208820b44deba70ea1037f3bd48a(_D_bucket_16000, _G_H_16007, D, _bucket_16020, _start_15999, _delta_15998, __D_bucket_16000_prev_16036, _G_L_16004, _active_16037, _D_reached_heavy_16027, _remaining_16021, _condition_16030, _init_arg_16041, finch_size(_D_bucket_16000, 0), finch_size(_G_H_16007, 1), finch_size(D, 0), finch_size(_D_reached_heavy_16027, 0))
                _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                _D_reached_heavy_16027 = glam_release!(_D_reached_heavy_16027, glam_args)
                _remaining_16021 = glam_release!(_remaining_16021, glam_args)
                _active_16035 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16041[]))), Int(_init_arg_16041[])))
                _init_arg_16041 = glam_release!(_init_arg_16041, glam_args)
                _init_arg_16070 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_bucket_16000_prev_16036, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _condition_16030, _delta_15998, _init_arg_16070, _start_15999, D, ) = kernel_07adea94545b41e886e5a52cc0797aae(_active_16037, __D_bucket_16000_prev_16036, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _condition_16030, _delta_15998, _start_15999, D, _init_arg_16070)
                _active_16037 = glam_release!(_active_16037, glam_args)
                __active_16037_alt_16069 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16070[]))), Int(_init_arg_16070[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16070[])), Finch.PlusOneVector(Int64[])))
                _init_arg_16070 = glam_release!(_init_arg_16070, glam_args)
                __active_16037_in_dense_16071 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _condition_16030, _delta_15998, _start_15999, D, ) = kernel_0ae0d7ab0bc0458594c37c3691b4cfdd(__D_bucket_16000_prev_16036, __active_16037_alt_16069, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _condition_16030, _delta_15998, _start_15999, D, __active_16037_in_dense_16071)
                while _condition_16030[]
                    _condition_16030 = glam_release!(_condition_16030, glam_args)
                    _lo_16023 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_16024 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_16000 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_16022 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_2953f68429bf4156a0974cb70dbe2099(_start_15999, _bucket_16020, _delta_15998, D, __D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _lo_16023, _hi_16024, _D_bucket_16000, _count_16022, _condition_16029, finch_size(D, 0), finch_size(_D_bucket_16000, 0))
                    _count_16022 = glam_release!(_count_16022, glam_args)
                    while _condition_16029[]
                        _condition_16029 = glam_release!(_condition_16029, glam_args)
                        _D_bucket_prev_16001 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16000, 0), ))
                        _D_reached_16025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16000, 0), ))
                        _count_16022 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_16062 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _D_bucket_prev_16001, _D_bucket_16000 = _D_bucket_16000, _D_bucket_prev_16001
                        (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _init_arg_16062, _lo_16023, _start_15999, D, ) = kernel_8aabfeab037041fda9a4f40bede80074(_D_bucket_16000, _G_L_16004, D, _lo_16023, _hi_16024, _active_16035, __D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _bucket_16020, _delta_15998, _start_15999, _D_bucket_prev_16001, _D_reached_16025, _count_16022, _condition_16029, _init_arg_16062, finch_size(_D_bucket_16000, 0), finch_size(_G_L_16004, 1), finch_size(D, 0), finch_size(_D_bucket_prev_16001, 0), finch_size(_D_reached_16025, 0))
                        _D_reached_16025 = glam_release!(_D_reached_16025, glam_args)
                        _count_16022 = glam_release!(_count_16022, glam_args)
                        __active_16035_alt_16061 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16062[]))), Int(_init_arg_16062[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16062[])), Finch.PlusOneVector(Int64[])))
                        _init_arg_16062 = glam_release!(_init_arg_16062, glam_args)
                        __active_16035_in_dense_16063 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_413be11b07e54844909e38548e15380a(__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_in_dense_16063)
                        while _condition_16029[]
                            _condition_16029 = glam_release!(_condition_16029, glam_args)
                            _active_16035 = glam_release!(_active_16035, glam_args)
                            _active_16035 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16001, 0), ))
                            _D_reached_16025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16001, 0), ))
                            _count_16022 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_bbe22a87e5584894bee0c2c5c95fa217(_D_bucket_prev_16001, _D_bucket_16000, _G_L_16004, D, _lo_16023, _hi_16024, __D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _bucket_16020, _delta_15998, _start_15999, _active_16035, _D_reached_16025, _count_16022, _condition_16029, finch_size(_D_bucket_prev_16001, 0), finch_size(_D_bucket_16000, 0), finch_size(_G_L_16004, 1), finch_size(D, 0), finch_size(_active_16035, 0), finch_size(_D_reached_16025, 0))
                            _D_reached_16025 = glam_release!(_D_reached_16025, glam_args)
                            _count_16022 = glam_release!(_count_16022, glam_args)
                            while _condition_16029[]
                                _condition_16029 = glam_release!(_condition_16029, glam_args)
                                if __active_16035_in_dense_16063[]
                                    __active_16035_in_dense_16063 = glam_release!(__active_16035_in_dense_16063, glam_args)
                                    _active_16035 = glam_release!(_active_16035, glam_args)
                                    _active_16035 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16001, 0), ))
                                    __active_16035_nnz_16066 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    __active_16035_use_dense_16064 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_16035_to_sparse_16065 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_to_sparse_16065, __active_16035_use_dense_16064, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_0f0cd01b99d641aab2c3f42b18da410e(_D_bucket_prev_16001, _D_bucket_16000, __D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _active_16035, __active_16035_nnz_16066, __active_16035_use_dense_16064, __active_16035_to_sparse_16065, finch_size(_D_bucket_prev_16001, 0), finch_size(_active_16035, 0))
                                    __active_16035_nnz_16066 = glam_release!(__active_16035_nnz_16066, glam_args)
                                    if __active_16035_to_sparse_16065[]
                                        __active_16035_to_sparse_16065 = glam_release!(__active_16035_to_sparse_16065, glam_args)
                                        __active_16035_alt_16061 = glam_release!(__active_16035_alt_16061, glam_args)
                                        __active_16035_alt_16061 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16035, 0), ))
                                        (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_use_dense_16064, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_0b4ab0311fb94b02a4eb7d14e7591aa7(_active_16035, __D_bucket_16000_prev_16036, __active_16035_use_dense_16064, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_alt_16061, finch_size(_active_16035, 0))
                                    else
                                        __active_16035_to_sparse_16065 = glam_release!(__active_16035_to_sparse_16065, glam_args)
                                    end
                                else
                                    __active_16035_in_dense_16063 = glam_release!(__active_16035_in_dense_16063, glam_args)
                                    __active_16035_alt_16061 = glam_release!(__active_16035_alt_16061, glam_args)
                                    __active_16035_alt_16061 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16001, 0), ))
                                    (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_21c6a999f30c45759b6d5feeed7cb783(_D_bucket_prev_16001, _D_bucket_16000, __D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_alt_16061, finch_size(_D_bucket_prev_16001, 0))
                                    __active_16035_stored_16067 = glam_dimension_size(__active_16035_alt_16061, 0)
                                    __active_16035_use_dense_16064 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_use_dense_16064, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_4cb42f6abcfe4262bddfe539345598c9(__active_16035_stored_16067, __active_16035_alt_16061, __D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_use_dense_16064)
                                    __active_16035_stored_16067 = glam_release!(__active_16035_stored_16067, glam_args)
                                    if __active_16035_use_dense_16064[]
                                        _active_16035 = glam_release!(_active_16035, glam_args)
                                        _active_16035 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16035_alt_16061, 0), ))
                                        (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_use_dense_16064, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_daaf3a7564e34c38a9d3e1d75a9bbdb3(__active_16035_alt_16061, __D_bucket_16000_prev_16036, __active_16035_use_dense_16064, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _active_16035, finch_size(__active_16035_alt_16061, 0))
                                    end
                                end
                                __active_16035_in_dense_16063 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16035_use_dense_16064, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_8dd5aa9c81b74feda8c63a4a8b3eca4c(__active_16035_use_dense_16064, __D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_in_dense_16063)
                                if __active_16035_use_dense_16064[]
                                    __active_16035_use_dense_16064 = glam_release!(__active_16035_use_dense_16064, glam_args)
                                    _D_reached_16025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16004, 1), ))
                                    (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_prev_16001, _D_reached_16025, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_244b32e0fa954dc2ac0361c20ff9baf9(_active_16035, _D_bucket_16000, _D_bucket_prev_16001, _G_L_16004, __D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _D_reached_16025, finch_size(_active_16035, 0), finch_size(_G_L_16004, 1))
                                    _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                                else
                                    __active_16035_use_dense_16064 = glam_release!(__active_16035_use_dense_16064, glam_args)
                                    _D_reached_16025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16004, 1), ))
                                    (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_prev_16001, _D_reached_16025, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_ffe1d0ebce254a4cabe5b41e2b526768(__active_16035_alt_16061, _D_bucket_16000, _D_bucket_prev_16001, _G_L_16004, __D_bucket_16000_prev_16036, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _D_reached_16025, finch_size(__active_16035_alt_16061, 0), finch_size(_G_L_16004, 1))
                                    _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                                end
                                _D_bucket_16000 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                _count_16022 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_16029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_519f0500c5394b0fa88509ba8245ebf8(D, _D_reached_16025, _lo_16023, _hi_16024, _D_bucket_prev_16001, __D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _start_15999, _D_bucket_16000, _count_16022, _condition_16029, finch_size(D, 0), finch_size(_D_reached_16025, 0), finch_size(_D_bucket_16000, 0))
                                _D_reached_16025 = glam_release!(_D_reached_16025, glam_args)
                                _count_16022 = glam_release!(_count_16022, glam_args)
                            end
                            _condition_16029 = glam_release!(_condition_16029, glam_args)
                            break
                        end
                        _condition_16029 = glam_release!(_condition_16029, glam_args)
                        __active_16035_in_alt_16068 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_alt_16068, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_8e66100e776c46df8c882781fad499fc(__active_16035_in_dense_16063, __D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_in_alt_16068)
                        __active_16035_in_dense_16063 = glam_release!(__active_16035_in_dense_16063, glam_args)
                        _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                        _D_bucket_prev_16001 = glam_release!(_D_bucket_prev_16001, glam_args)
                        if __active_16035_in_alt_16068[]
                            __active_16035_in_alt_16068 = glam_release!(__active_16035_in_alt_16068, glam_args)
                            _active_16035 = glam_release!(_active_16035, glam_args)
                            _active_16035 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16035_alt_16061, 0), ))
                            (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_6e8986ea881248f7be4529c5613ef2fe(__active_16035_alt_16061, __D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _active_16035, finch_size(__active_16035_alt_16061, 0))
                            __active_16035_alt_16061 = glam_release!(__active_16035_alt_16061, glam_args)
                        else
                            __active_16035_in_alt_16068 = glam_release!(__active_16035_in_alt_16068, glam_args)
                            __active_16035_alt_16061 = glam_release!(__active_16035_alt_16061, glam_args)
                        end
                        break
                    end
                    _condition_16029 = glam_release!(_condition_16029, glam_args)
                    _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                    _D_bucket_16000 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _active_16037 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_heavy_16027 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _remaining_16021 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16030 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _condition_16030, _delta_15998, _start_15999, D, ) = kernel_1788cdd59fc840048caf0bea3ad23417(D, _lo_16023, _hi_16024, __D_bucket_16000_prev_16036, _G_H_16007, _bucket_16020, _start_15999, _delta_15998, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_L_16004, _active_16035, _D_bucket_16000, _active_16037, _D_reached_heavy_16027, _remaining_16021, _condition_16030, finch_size(D, 0), finch_size(__D_bucket_16000_prev_16036, 0), finch_size(_G_H_16007, 1), finch_size(_active_16037, 0), finch_size(_D_reached_heavy_16027, 0))
                    _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                    _D_reached_heavy_16027 = glam_release!(_D_reached_heavy_16027, glam_args)
                    _hi_16024 = glam_release!(_hi_16024, glam_args)
                    _lo_16023 = glam_release!(_lo_16023, glam_args)
                    _remaining_16021 = glam_release!(_remaining_16021, glam_args)
                    while _condition_16030[]
                        _condition_16030 = glam_release!(_condition_16030, glam_args)
                        _lo_16023 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_16024 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_16000 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _count_16022 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_b3bfcd4a299d4a51bf1b5f196527d387(_start_15999, _bucket_16020, _delta_15998, D, __D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _lo_16023, _hi_16024, _D_bucket_16000, _count_16022, _condition_16029, finch_size(D, 0), finch_size(_D_bucket_16000, 0))
                        _count_16022 = glam_release!(_count_16022, glam_args)
                        while _condition_16029[]
                            _condition_16029 = glam_release!(_condition_16029, glam_args)
                            _D_bucket_prev_16001 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16000, 0), ))
                            _D_reached_16025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16000, 0), ))
                            _count_16022 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_16029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_16062 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _D_bucket_prev_16001, _D_bucket_16000 = _D_bucket_16000, _D_bucket_prev_16001
                            (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _init_arg_16062, _lo_16023, _start_15999, D, ) = kernel_81a030b0a89d49798b4794990609d7dd(_D_bucket_16000, _G_L_16004, D, _lo_16023, _hi_16024, _active_16035, __D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _active_16037, _bucket_16020, _delta_15998, _start_15999, _D_bucket_prev_16001, _D_reached_16025, _count_16022, _condition_16029, _init_arg_16062, finch_size(_D_bucket_16000, 0), finch_size(_G_L_16004, 1), finch_size(D, 0), finch_size(_D_bucket_prev_16001, 0), finch_size(_D_reached_16025, 0))
                            _D_reached_16025 = glam_release!(_D_reached_16025, glam_args)
                            _count_16022 = glam_release!(_count_16022, glam_args)
                            __active_16035_alt_16061 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16062[]))), Int(_init_arg_16062[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16062[])), Finch.PlusOneVector(Int64[])))
                            _init_arg_16062 = glam_release!(_init_arg_16062, glam_args)
                            __active_16035_in_dense_16063 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_47796b54e4704c9cab94b8d21cf5a4c5(__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_in_dense_16063)
                            while _condition_16029[]
                                _condition_16029 = glam_release!(_condition_16029, glam_args)
                                _active_16035 = glam_release!(_active_16035, glam_args)
                                _active_16035 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16001, 0), ))
                                _D_reached_16025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16001, 0), ))
                                _count_16022 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                _condition_16029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_01d6a0502ff04927801f898fd09fae72(_D_bucket_prev_16001, _D_bucket_16000, _G_L_16004, D, _lo_16023, _hi_16024, __D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _active_16037, _bucket_16020, _delta_15998, _start_15999, _active_16035, _D_reached_16025, _count_16022, _condition_16029, finch_size(_D_bucket_prev_16001, 0), finch_size(_D_bucket_16000, 0), finch_size(_G_L_16004, 1), finch_size(D, 0), finch_size(_active_16035, 0), finch_size(_D_reached_16025, 0))
                                _D_reached_16025 = glam_release!(_D_reached_16025, glam_args)
                                _count_16022 = glam_release!(_count_16022, glam_args)
                                while _condition_16029[]
                                    _condition_16029 = glam_release!(_condition_16029, glam_args)
                                    if __active_16035_in_dense_16063[]
                                        __active_16035_in_dense_16063 = glam_release!(__active_16035_in_dense_16063, glam_args)
                                        _active_16035 = glam_release!(_active_16035, glam_args)
                                        _active_16035 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_prev_16001, 0), ))
                                        __active_16035_nnz_16066 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                        __active_16035_use_dense_16064 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_16035_to_sparse_16065 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_to_sparse_16065, __active_16035_use_dense_16064, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_ba297c4722d7433e9db8bf1706fdb158(_D_bucket_prev_16001, _D_bucket_16000, __D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _active_16035, __active_16035_nnz_16066, __active_16035_use_dense_16064, __active_16035_to_sparse_16065, finch_size(_D_bucket_prev_16001, 0), finch_size(_active_16035, 0))
                                        __active_16035_nnz_16066 = glam_release!(__active_16035_nnz_16066, glam_args)
                                        if __active_16035_to_sparse_16065[]
                                            __active_16035_to_sparse_16065 = glam_release!(__active_16035_to_sparse_16065, glam_args)
                                            __active_16035_alt_16061 = glam_release!(__active_16035_alt_16061, glam_args)
                                            __active_16035_alt_16061 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16035, 0), ))
                                            (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_use_dense_16064, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_a1063e6e54df48638235cc99efbd81d0(_active_16035, __D_bucket_16000_prev_16036, __active_16035_use_dense_16064, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_alt_16061, finch_size(_active_16035, 0))
                                        else
                                            __active_16035_to_sparse_16065 = glam_release!(__active_16035_to_sparse_16065, glam_args)
                                        end
                                    else
                                        __active_16035_in_dense_16063 = glam_release!(__active_16035_in_dense_16063, glam_args)
                                        __active_16035_alt_16061 = glam_release!(__active_16035_alt_16061, glam_args)
                                        __active_16035_alt_16061 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_16001, 0), ))
                                        (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_574b9f98690d476c9c62f07a0090d118(_D_bucket_prev_16001, _D_bucket_16000, __D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_alt_16061, finch_size(_D_bucket_prev_16001, 0))
                                        __active_16035_stored_16067 = glam_dimension_size(__active_16035_alt_16061, 0)
                                        __active_16035_use_dense_16064 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_use_dense_16064, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_2370430d7b2e4e71b6e945492b81481a(__active_16035_stored_16067, __active_16035_alt_16061, __D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_use_dense_16064)
                                        __active_16035_stored_16067 = glam_release!(__active_16035_stored_16067, glam_args)
                                        if __active_16035_use_dense_16064[]
                                            _active_16035 = glam_release!(_active_16035, glam_args)
                                            _active_16035 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16035_alt_16061, 0), ))
                                            (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_use_dense_16064, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_411970e372664b72af95127db588d340(__active_16035_alt_16061, __D_bucket_16000_prev_16036, __active_16035_use_dense_16064, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _active_16035, finch_size(__active_16035_alt_16061, 0))
                                        end
                                    end
                                    __active_16035_in_dense_16063 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16035_use_dense_16064, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_87d1514c8c964eb08b87d68f031082c6(__active_16035_use_dense_16064, __D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_in_dense_16063)
                                    if __active_16035_use_dense_16064[]
                                        __active_16035_use_dense_16064 = glam_release!(__active_16035_use_dense_16064, glam_args)
                                        _D_reached_16025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16004, 1), ))
                                        (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_prev_16001, _D_reached_16025, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_6ff7b6fe071341cbbafdd4d7aec70855(_active_16035, _D_bucket_16000, _D_bucket_prev_16001, _G_L_16004, __D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _D_reached_16025, finch_size(_active_16035, 0), finch_size(_G_L_16004, 1))
                                        _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                                    else
                                        __active_16035_use_dense_16064 = glam_release!(__active_16035_use_dense_16064, glam_args)
                                        _D_reached_16025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_16004, 1), ))
                                        (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_prev_16001, _D_reached_16025, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_3563efe95e2f4d28b5940575fd5cd113(__active_16035_alt_16061, _D_bucket_16000, _D_bucket_prev_16001, _G_L_16004, __D_bucket_16000_prev_16036, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _D_reached_16025, finch_size(__active_16035_alt_16061, 0), finch_size(_G_L_16004, 1))
                                        _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                                    end
                                    _D_bucket_16000 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                                    _count_16022 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                                    _condition_16029 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _D_bucket_prev_16001, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _condition_16029, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_d39b910033d64177ae8588131729b10b(D, _D_reached_16025, _lo_16023, _hi_16024, _D_bucket_prev_16001, __D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_dense_16063, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, _D_bucket_16000, _count_16022, _condition_16029, finch_size(D, 0), finch_size(_D_reached_16025, 0), finch_size(_D_bucket_16000, 0))
                                    _D_reached_16025 = glam_release!(_D_reached_16025, glam_args)
                                    _count_16022 = glam_release!(_count_16022, glam_args)
                                end
                                _condition_16029 = glam_release!(_condition_16029, glam_args)
                                break
                            end
                            _condition_16029 = glam_release!(_condition_16029, glam_args)
                            __active_16035_in_alt_16068 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16035_in_alt_16068, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_14812b2e6ee94573af4006c1245c937f(__active_16035_in_dense_16063, __D_bucket_16000_prev_16036, __active_16035_alt_16061, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, __active_16035_in_alt_16068)
                            __active_16035_in_dense_16063 = glam_release!(__active_16035_in_dense_16063, glam_args)
                            _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                            _D_bucket_prev_16001 = glam_release!(_D_bucket_prev_16001, glam_args)
                            if __active_16035_in_alt_16068[]
                                __active_16035_in_alt_16068 = glam_release!(__active_16035_in_alt_16068, glam_args)
                                _active_16035 = glam_release!(_active_16035, glam_args)
                                _active_16035 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16035_alt_16061, 0), ))
                                (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, ) = kernel_f80c857caa8d49ae89464edf367bba02(__active_16035_alt_16061, __D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16037, _bucket_16020, _delta_15998, _hi_16024, _lo_16023, _start_15999, D, _active_16035, finch_size(__active_16035_alt_16061, 0))
                                __active_16035_alt_16061 = glam_release!(__active_16035_alt_16061, glam_args)
                            else
                                __active_16035_in_alt_16068 = glam_release!(__active_16035_in_alt_16068, glam_args)
                                __active_16035_alt_16061 = glam_release!(__active_16035_alt_16061, glam_args)
                            end
                            break
                        end
                        _condition_16029 = glam_release!(_condition_16029, glam_args)
                        _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                        _D_bucket_16000 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, D, ) = kernel_53a9ced84f184cc2b888640d813c94a9(D, _lo_16023, _hi_16024, __D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, _D_bucket_16000, finch_size(D, 0))
                        _hi_16024 = glam_release!(_hi_16024, glam_args)
                        _lo_16023 = glam_release!(_lo_16023, glam_args)
                        if __active_16037_in_dense_16071[]
                            __active_16037_in_dense_16071 = glam_release!(__active_16037_in_dense_16071, glam_args)
                            _active_16037 = glam_release!(_active_16037, glam_args)
                            _active_16037 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_16000_prev_16036, 0), ))
                            __active_16037_nnz_16074 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            __active_16037_use_dense_16072 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_16037_to_sparse_16073 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_to_sparse_16073, __active_16037_use_dense_16072, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, D, ) = kernel_b1d265c92fb2471a83fb44984637ef4d(__D_bucket_16000_prev_16036, _D_bucket_16000, __active_16037_alt_16069, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _start_15999, D, _active_16037, __active_16037_nnz_16074, __active_16037_use_dense_16072, __active_16037_to_sparse_16073, finch_size(__D_bucket_16000_prev_16036, 0), finch_size(_active_16037, 0))
                            __active_16037_nnz_16074 = glam_release!(__active_16037_nnz_16074, glam_args)
                            if __active_16037_to_sparse_16073[]
                                __active_16037_to_sparse_16073 = glam_release!(__active_16037_to_sparse_16073, glam_args)
                                __active_16037_alt_16069 = glam_release!(__active_16037_alt_16069, glam_args)
                                __active_16037_alt_16069 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16037, 0), ))
                                (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_use_dense_16072, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, D, ) = kernel_8557ac9ac75d4f6da08ed351226603cc(_active_16037, __D_bucket_16000_prev_16036, __active_16037_use_dense_16072, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _start_15999, D, __active_16037_alt_16069, finch_size(_active_16037, 0))
                            else
                                __active_16037_to_sparse_16073 = glam_release!(__active_16037_to_sparse_16073, glam_args)
                            end
                        else
                            __active_16037_in_dense_16071 = glam_release!(__active_16037_in_dense_16071, glam_args)
                            __active_16037_alt_16069 = glam_release!(__active_16037_alt_16069, glam_args)
                            __active_16037_alt_16069 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_16000_prev_16036, 0), ))
                            (__D_bucket_16000_prev_16036, __active_16037_alt_16069, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, D, ) = kernel_1ba4832bceed43b699e165905456ebf6(__D_bucket_16000_prev_16036, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, D, __active_16037_alt_16069, finch_size(__D_bucket_16000_prev_16036, 0))
                            __active_16037_stored_16075 = glam_dimension_size(__active_16037_alt_16069, 0)
                            __active_16037_use_dense_16072 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_use_dense_16072, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, D, ) = kernel_dbdc4ba18e7e4a599c6887ecb31c33b1(__active_16037_stored_16075, __active_16037_alt_16069, __D_bucket_16000_prev_16036, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, D, __active_16037_use_dense_16072)
                            __active_16037_stored_16075 = glam_release!(__active_16037_stored_16075, glam_args)
                            if __active_16037_use_dense_16072[]
                                _active_16037 = glam_release!(_active_16037, glam_args)
                                _active_16037 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16037_alt_16069, 0), ))
                                (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_use_dense_16072, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, D, ) = kernel_f6a45184e89f4f1c8bbcfc0a3d9c669f(__active_16037_alt_16069, __D_bucket_16000_prev_16036, __active_16037_use_dense_16072, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _start_15999, D, _active_16037, finch_size(__active_16037_alt_16069, 0))
                            end
                        end
                        __active_16037_in_dense_16071 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, __active_16037_use_dense_16072, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, D, ) = kernel_5bb2279beb7a4b7fa2df5fcca18c27a2(__active_16037_use_dense_16072, __D_bucket_16000_prev_16036, __active_16037_alt_16069, _D_bucket_16000, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, D, __active_16037_in_dense_16071)
                        if __active_16037_use_dense_16072[]
                            __active_16037_use_dense_16072 = glam_release!(__active_16037_use_dense_16072, glam_args)
                            _D_reached_heavy_16027 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_16007, 1), ))
                            (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_reached_heavy_16027, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, D, ) = kernel_d85137f04d9e4be588d0b47f26f094b7(_active_16037, _D_bucket_16000, __D_bucket_16000_prev_16036, _G_H_16007, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_L_16004, _active_16035, _bucket_16020, _delta_15998, _start_15999, D, _D_reached_heavy_16027, finch_size(_active_16037, 0), finch_size(_G_H_16007, 1))
                            _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                        else
                            __active_16037_use_dense_16072 = glam_release!(__active_16037_use_dense_16072, glam_args)
                            _D_reached_heavy_16027 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_16007, 1), ))
                            (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _D_reached_heavy_16027, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, D, ) = kernel_ca78cc7d25294f8b851bda24f57346f7(__active_16037_alt_16069, _D_bucket_16000, __D_bucket_16000_prev_16036, _G_H_16007, __active_16037_in_dense_16071, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _delta_15998, _start_15999, D, _D_reached_heavy_16027, finch_size(__active_16037_alt_16069, 0), finch_size(_G_H_16007, 1))
                            _D_bucket_16000 = glam_release!(_D_bucket_16000, glam_args)
                        end
                        _remaining_16021 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_16030 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _bucket_16020, _condition_16030, _delta_15998, _start_15999, D, ) = kernel_24bdcdb4f1964d77a8950396a205c5b3(D, _D_reached_heavy_16027, _bucket_16020, _start_15999, _delta_15998, __D_bucket_16000_prev_16036, __active_16037_alt_16069, __active_16037_in_dense_16071, _G_H_16007, _G_L_16004, _active_16035, _active_16037, _remaining_16021, _condition_16030, finch_size(D, 0), finch_size(_D_reached_heavy_16027, 0))
                        _D_reached_heavy_16027 = glam_release!(_D_reached_heavy_16027, glam_args)
                        _remaining_16021 = glam_release!(_remaining_16021, glam_args)
                    end
                    _condition_16030 = glam_release!(_condition_16030, glam_args)
                    break
                end
                _condition_16030 = glam_release!(_condition_16030, glam_args)
                __active_16037_in_alt_16076 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_16037_in_alt_16076, D, ) = kernel_e2204e7a2ef14c6e9dcf54376976d3f8(__active_16037_in_dense_16071, D, __active_16037_in_alt_16076)
                __D_bucket_16000_prev_16036 = glam_release!(__D_bucket_16000_prev_16036, glam_args)
                __active_16037_alt_16069 = glam_release!(__active_16037_alt_16069, glam_args)
                __active_16037_in_dense_16071 = glam_release!(__active_16037_in_dense_16071, glam_args)
                _G_H_16007 = glam_release!(_G_H_16007, glam_args)
                _G_L_16004 = glam_release!(_G_L_16004, glam_args)
                _active_16035 = glam_release!(_active_16035, glam_args)
                _active_16037 = glam_release!(_active_16037, glam_args)
                _bucket_16020 = glam_release!(_bucket_16020, glam_args)
                _delta_15998 = glam_release!(_delta_15998, glam_args)
                _start_15999 = glam_release!(_start_15999, glam_args)
                if __active_16037_in_alt_16076[]
                    __active_16037_in_alt_16076 = glam_release!(__active_16037_in_alt_16076, glam_args)
                else
                    __active_16037_in_alt_16076 = glam_release!(__active_16037_in_alt_16076, glam_args)
                end
                break
            end
            _condition_16030 = glam_release!(_condition_16030, glam_args)
            _G_H_16007 = glam_release!(_G_H_16007, glam_args)
            _G_L_16004 = glam_release!(_G_L_16004, glam_args)
            _bucket_16020 = glam_release!(_bucket_16020, glam_args)
            _delta_15998 = glam_release!(_delta_15998, glam_args)
            _start_15999 = glam_release!(_start_15999, glam_args)
        end
    else
        _condition_16033 = glam_release!(_condition_16033, glam_args)
        _changed_16099 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_16099, D, G, ) = kernel_d3e07ac4b0ec4999ba59806f9a3623f9(D, G, _changed_16099)
        while _changed_16099[]
            _changed_16099 = glam_release!(_changed_16099, glam_args)
            _D_prev_16038 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_16044 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_16038, _init_arg_16044, D, G, ) = kernel_f685a3a5cc0e4953bf50071f86f40486(D, G, _D_prev_16038, _init_arg_16044, finch_size(D, 0))
            _active_16039 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16044[]))), Int(_init_arg_16044[])))
            _init_arg_16044 = glam_release!(_init_arg_16044, glam_args)
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _init_arg_16078 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_prev_16038, _init_arg_16078, D, G, ) = kernel_c2cf799502e84957aca8c150ec587e46(D, G, _active_16039, _D_prev_16038, D_new, _init_arg_16078, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            _active_16039 = glam_release!(_active_16039, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_16039_alt_16077 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16078[]))), Int(_init_arg_16078[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_16078[])), Finch.PlusOneVector(Int64[])))
            _init_arg_16078 = glam_release!(_init_arg_16078, glam_args)
            __active_16039_in_dense_16079 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_16092 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_16039_alt_16077, __active_16039_in_dense_16079, _D_prev_16038, _changed_16092, D, G, ) = kernel_779b713ca7bf4e7c843db8b3dcbe0155(__active_16039_alt_16077, _D_prev_16038, D, G, __active_16039_in_dense_16079, _changed_16092)
            while _changed_16092[]
                _changed_16092 = glam_release!(_changed_16092, glam_args)
                _active_16039 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16038, 0), ))
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16038, 0), ))
                _changed_16085 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_16039_alt_16077, __active_16039_in_dense_16079, _D_prev_16038, _active_16039, _changed_16085, D, G, ) = kernel_924b5b8938a14abd90e0609972ff422f(_D_prev_16038, D, G, __active_16039_alt_16077, __active_16039_in_dense_16079, _active_16039, D_new, _changed_16085, finch_size(_D_prev_16038, 0), finch_size(G, 1), finch_size(_active_16039, 0), finch_size(D_new, 0))
                D_new = glam_release!(D_new, glam_args)
                while _changed_16085[]
                    _changed_16085 = glam_release!(_changed_16085, glam_args)
                    __D_prev_16038_prev_16086 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16038, 0), ))
                    (__D_prev_16038_prev_16086, __active_16039_alt_16077, __active_16039_in_dense_16079, _D_prev_16038, _active_16039, D, G, ) = kernel_0d04ba3e21574ec5a4c5f61536ab7b0c(_D_prev_16038, __active_16039_alt_16077, __active_16039_in_dense_16079, _active_16039, D, G, __D_prev_16038_prev_16086, finch_size(_D_prev_16038, 0))
                    if __active_16039_in_dense_16079[]
                        __active_16039_in_dense_16079 = glam_release!(__active_16039_in_dense_16079, glam_args)
                        _active_16039 = glam_release!(_active_16039, glam_args)
                        _active_16039 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_16038, 0), ))
                        __active_16039_nnz_16082 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_16039_use_dense_16080 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_16039_to_sparse_16081 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_16038_prev_16086, __active_16039_alt_16077, __active_16039_to_sparse_16081, __active_16039_use_dense_16080, _D_prev_16038, _active_16039, D, G, ) = kernel_8ec828afa76d4f519123bf4d413aad29(_D_prev_16038, D, __D_prev_16038_prev_16086, __active_16039_alt_16077, G, _active_16039, __active_16039_nnz_16082, __active_16039_use_dense_16080, __active_16039_to_sparse_16081, finch_size(_D_prev_16038, 0), finch_size(_active_16039, 0))
                        __active_16039_nnz_16082 = glam_release!(__active_16039_nnz_16082, glam_args)
                        if __active_16039_to_sparse_16081[]
                            __active_16039_to_sparse_16081 = glam_release!(__active_16039_to_sparse_16081, glam_args)
                            __active_16039_alt_16077 = glam_release!(__active_16039_alt_16077, glam_args)
                            __active_16039_alt_16077 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_16039, 0), ))
                            (__D_prev_16038_prev_16086, __active_16039_alt_16077, __active_16039_use_dense_16080, _D_prev_16038, _active_16039, D, G, ) = kernel_bf436a4f9ff240879ae538809c337bad(_active_16039, __D_prev_16038_prev_16086, __active_16039_use_dense_16080, _D_prev_16038, D, G, __active_16039_alt_16077, finch_size(_active_16039, 0))
                        else
                            __active_16039_to_sparse_16081 = glam_release!(__active_16039_to_sparse_16081, glam_args)
                        end
                    else
                        __active_16039_in_dense_16079 = glam_release!(__active_16039_in_dense_16079, glam_args)
                        __active_16039_alt_16077 = glam_release!(__active_16039_alt_16077, glam_args)
                        __active_16039_alt_16077 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_16038, 0), ))
                        (__D_prev_16038_prev_16086, __active_16039_alt_16077, _D_prev_16038, _active_16039, D, G, ) = kernel_8ee79528b5e64cd496aa46c775db2dc5(_D_prev_16038, D, __D_prev_16038_prev_16086, _active_16039, G, __active_16039_alt_16077, finch_size(_D_prev_16038, 0))
                        __active_16039_stored_16083 = glam_dimension_size(__active_16039_alt_16077, 0)
                        __active_16039_use_dense_16080 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_16038_prev_16086, __active_16039_alt_16077, __active_16039_use_dense_16080, _D_prev_16038, _active_16039, D, G, ) = kernel_b92503c09bdf43c59882ac4206228101(__active_16039_stored_16083, __active_16039_alt_16077, __D_prev_16038_prev_16086, _D_prev_16038, _active_16039, D, G, __active_16039_use_dense_16080)
                        __active_16039_stored_16083 = glam_release!(__active_16039_stored_16083, glam_args)
                        if __active_16039_use_dense_16080[]
                            _active_16039 = glam_release!(_active_16039, glam_args)
                            _active_16039 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_16039_alt_16077, 0), ))
                            (__D_prev_16038_prev_16086, __active_16039_alt_16077, __active_16039_use_dense_16080, _D_prev_16038, _active_16039, D, G, ) = kernel_238b0e76e6344a89ad70bae23e6d6bba(__active_16039_alt_16077, __D_prev_16038_prev_16086, __active_16039_use_dense_16080, _D_prev_16038, D, G, _active_16039, finch_size(__active_16039_alt_16077, 0))
                        end
                    end
                    __active_16039_in_dense_16079 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_prev_16038_prev_16086, __active_16039_alt_16077, __active_16039_in_dense_16079, __active_16039_use_dense_16080, _D_prev_16038, _active_16039, D, G, ) = kernel_352499299b8a4f04af19b32656aef699(__active_16039_use_dense_16080, __D_prev_16038_prev_16086, __active_16039_alt_16077, _D_prev_16038, _active_16039, D, G, __active_16039_in_dense_16079)
                    if __active_16039_use_dense_16080[]
                        __active_16039_use_dense_16080 = glam_release!(__active_16039_use_dense_16080, glam_args)
                        D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__D_prev_16038_prev_16086, __active_16039_alt_16077, __active_16039_in_dense_16079, _D_prev_16038, _active_16039, D, D_new, G, ) = kernel_aa6ddababca9421588c1b1177ff432e7(_active_16039, D, _D_prev_16038, G, __D_prev_16038_prev_16086, __active_16039_alt_16077, __active_16039_in_dense_16079, D_new, finch_size(_active_16039, 0), finch_size(G, 1))
                    else
                        __active_16039_use_dense_16080 = glam_release!(__active_16039_use_dense_16080, glam_args)
                        D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__D_prev_16038_prev_16086, __active_16039_alt_16077, __active_16039_in_dense_16079, _D_prev_16038, _active_16039, D, D_new, G, ) = kernel_8928540d1b424039a91a1220baeaa387(__active_16039_alt_16077, D, _D_prev_16038, G, __D_prev_16038_prev_16086, __active_16039_in_dense_16079, _active_16039, D_new, finch_size(__active_16039_alt_16077, 0), finch_size(G, 1))
                    end
                    __D_prev_16038_changed_16088 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_16091 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_16085 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_16039_alt_16077, __active_16039_in_dense_16079, _D_prev_16038, _active_16039, _changed_16085, D, G, ) = kernel_a5521a5adf20480b8c8df43eeba296cd(D, D_new, _D_prev_16038, __D_prev_16038_prev_16086, __active_16039_alt_16077, __active_16039_in_dense_16079, _active_16039, G, __D_prev_16038_changed_16088, _D_changed_16091, _changed_16085, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_16038, 0))
                    __D_prev_16038_changed_16088 = glam_release!(__D_prev_16038_changed_16088, glam_args)
                    __D_prev_16038_prev_16086 = glam_release!(__D_prev_16038_prev_16086, glam_args)
                    _D_changed_16091 = glam_release!(_D_changed_16091, glam_args)
                    D_new = glam_release!(D_new, glam_args)
                end
                _changed_16085 = glam_release!(_changed_16085, glam_args)
                break
            end
            _changed_16092 = glam_release!(_changed_16092, glam_args)
            __active_16039_in_alt_16084 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_16039_in_alt_16084, D, ) = kernel_e2204e7a2ef14c6e9dcf54376976d3f8(__active_16039_in_dense_16079, D, __active_16039_in_alt_16084)
            __active_16039_alt_16077 = glam_release!(__active_16039_alt_16077, glam_args)
            __active_16039_in_dense_16079 = glam_release!(__active_16039_in_dense_16079, glam_args)
            _D_prev_16038 = glam_release!(_D_prev_16038, glam_args)
            _active_16039 = glam_release!(_active_16039, glam_args)
            if __active_16039_in_alt_16084[]
                __active_16039_in_alt_16084 = glam_release!(__active_16039_in_alt_16084, glam_args)
            else
                __active_16039_in_alt_16084 = glam_release!(__active_16039_in_alt_16084, glam_args)
            end
            break
        end
        _changed_16099 = glam_release!(_changed_16099, glam_args)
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
