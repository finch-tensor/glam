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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#26593 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#26594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#26594, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#26558 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#26559 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#26554, #init_arg#26558, #init_arg#26559, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_14766a7b0e9a4f07b25a876c555dd268(v0,v1,v2,v3,v4,v5,v6,v7)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#26568 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#26592 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#26556, #condition#26592, #delta#26554, #start#26555, D, G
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
    Finch.@finch_kernel function kernel_8349072688e745c0a48b640cecab7287(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#26570 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26578 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#26601 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#26602 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #bucket#26569, #condition#26578, #delta#26554, #init_arg#26601, #init_arg#26602, #start#26555, D, G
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
    Finch.@finch_kernel function kernel_b3052e7379e844869e50f1ae2bdeeee2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
# arguments: #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#26572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#26571 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26577 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#26556, #active#26595, #bucket#26569, #condition#26577, #delta#26554, #hi#26573, #lo#26572, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_8cfad987ca9a4f40b235abba93480975(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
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
        return v8,v4,v1,v10,v2,v7,v6,v0,v3,v5
    end
end)

# block kernel 5
# arguments: #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#26572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26574 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#26571 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26577 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#26612 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#26613 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#26556, #D_bucket_prev#26557, #active#26595, #bucket#26569, #condition#26577, #delta#26554, #hi#26573, #init_arg#26612, #init_arg#26613, #lo#26572, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = 1
        v16 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v23 = 1
        v24 = 1
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_d75b797e245c43919bcf8997eb8bf92e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v19,v20,v23,v24,v25,v26)
        v10 .= Inf
        for v27 = 1:v23
            for v28 = 1:v24
                if !isequal(v9[v28,v27],Inf)
                    for v29 = 1:v18
                        if !isequal((v9[v28,v27] + v1[v29,v28]),Inf)
                            v10[v29,v27] <<min>>= (v9[v28,v27] + v1[v29,v28])
                        end
                    end
                end
            end
        end
        for v30 = 1:v25
            for v31 = 1:v26
                v2[v31,v30] <<min>>= v10[v31,v30]
            end
        end
        v0 .= Inf
        for v32 = 1:v19
            for v33 = 1:v20
                v0[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v33,v32] >= v3[]),(v2[v33,v32] < v4[])),v2[v33,v32],Inf)
            end
        end
        v11 .= 0
        for v34 = 1:v15
            for v35 = 1:v16
                v11[] += !isequal(v0[v35,v34],v9[v35,v34])
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v5,0)
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= finch_size(v5,1)
        return v0,v9,v5,v6,v12,v7,v4,v13,v14,v3,v8,v2,v1
    end
end)

# block kernel 6
# arguments: ##active#26595_alt#26611 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26577 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_in_dense#26614 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26595_alt#26611, ##active#26595_in_dense#26614, #D_bucket#26556, #D_bucket_prev#26557, #active#26595, #bucket#26569, #condition#26577, #delta#26554, #hi#26573, #lo#26572, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8ed6a732f0124323a5242095aa581110(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 7
# arguments: #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#26572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26595_alt#26611 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_in_dense#26614 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26574 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#26571 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26577 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26595_alt#26611, ##active#26595_in_dense#26614, #D_bucket#26556, #D_bucket_prev#26557, #active#26595, #bucket#26569, #condition#26577, #delta#26554, #hi#26573, #lo#26572, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v25 = 1
        v26 = 1
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_542bdbb04b154599b429f55ef46542e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v21,v22,v25,v26,v27,v28)
        v11 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                v11[v30,v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v30,v29],v1[v30,v29]),v1[v30,v29],Inf)
            end
        end
        for v31 = 1:v25
            for v32 = 1:v26
                if !isequal(v11[v32,v31],Inf)
                    v0[v32,v31] := v1[v32,v31]
                end
            end
        end
        v12 .= Inf
        for v33 = 1:v25
            for v34 = 1:v26
                if !isequal(v11[v34,v33],Inf)
                    for v35 = 1:v20
                        if !isequal((v11[v34,v33] + v2[v35,v34]),Inf)
                            v12[v35,v33] <<min>>= (v11[v34,v33] + v2[v35,v34])
                        end
                    end
                end
            end
        end
        for v36 = 1:v27
            for v37 = 1:v28
                v3[v37,v36] <<min>>= v12[v37,v36]
            end
        end
        v1 .= Inf
        for v38 = 1:v21
            for v39 = 1:v22
                v1[v39,v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v39,v38] >= v4[]),(v3[v39,v38] < v5[])),v3[v39,v38],Inf)
            end
        end
        v13 .= 0
        for v40 = 1:v17
            for v41 = 1:v18
                v13[] += !isequal(v1[v41,v40],v0[v41,v40])
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v6,v7,v1,v0,v11,v8,v14,v9,v5,v4,v10,v3,v2
    end
end)

# block kernel 8
# arguments: #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_alt#26611 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_nnz#26617 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#26595_use_dense#26615 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26595_to_sparse#26616 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26595_alt#26611, ##active#26595_to_sparse#26616, ##active#26595_use_dense#26615, #D_bucket#26556, #D_bucket_prev#26557, #active#26595, #bucket#26569, #delta#26554, #hi#26573, #lo#26572, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_890842b76e6b4e67b6e6bc647ddcaf4c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v24,v25)
        v10 .= Inf
        for v26 = 1:v14
            for v27 = 1:v15
                v10[v27,v26] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v27,v26],v1[v27,v26]),v1[v27,v26],Inf)
            end
        end
        v11 .= 0
        for v28 = 1:v24
            for v29 = 1:v25
                v11[] += !isequal(v10[v29,v28],Inf)
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > (0.1 * (finch_size(v10,0) * finch_size(v10,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v13,v12,v1,v0,v10,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 9
# arguments: #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_use_dense#26615 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_alt#26611 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#26595_alt#26611, ##active#26595_use_dense#26615, #D_bucket#26556, #D_bucket_prev#26557, #active#26595, #bucket#26569, #delta#26554, #hi#26573, #lo#26572, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_7574ba3e7e9d42a7bd7ead535ecd7b7d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                if !isequal(v0[v25,v24],Inf)
                    v11[v25,v24] <<Finch.initwrite(Inf)>>= v0[v25,v24]
                end
            end
        end
        return v11,v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 10
# arguments: #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_alt#26611 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#26595_alt#26611, #D_bucket#26556, #D_bucket_prev#26557, #active#26595, #bucket#26569, #delta#26554, #hi#26573, #lo#26572, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_e600017722bb4a72a9b114232fffa4f9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v23 = 1:v11
            for v24 = 1:v12
                if !isequal(ifelse(!isequal(v0[v24,v23],v1[v24,v23]),v1[v24,v23],Inf),Inf)
                    v10[v24,v23] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24,v23],v1[v24,v23]),v1[v24,v23],Inf)
                end
            end
        end
        return v10,v1,v0,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 11
# arguments: ##active#26595_stored#26618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26595_alt#26611 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_use_dense#26615 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26595_alt#26611, ##active#26595_use_dense#26615, #D_bucket#26556, #D_bucket_prev#26557, #active#26595, #bucket#26569, #delta#26554, #hi#26573, #lo#26572, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7ba2dbf8e3a64dbbabcc89c6b475048f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 12
# arguments: ##active#26595_alt#26611 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_use_dense#26615 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#26595_alt#26611, ##active#26595_use_dense#26615, #D_bucket#26556, #D_bucket_prev#26557, #active#26595, #bucket#26569, #delta#26554, #hi#26573, #lo#26572, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_6e90454f3baf4cc29398e418ce38486d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                v11[v25,v24] <<Finch.initwrite(Inf)>>= v0[v25,v24]
            end
        end
        return v0,v1,v2,v3,v11,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 13
# arguments: ##active#26595_use_dense#26615 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26595_alt#26611 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_in_dense#26614 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26595_alt#26611, ##active#26595_in_dense#26614, ##active#26595_use_dense#26615, #D_bucket#26556, #D_bucket_prev#26557, #active#26595, #bucket#26569, #delta#26554, #hi#26573, #lo#26572, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bafc35a291e548cd844399b08fbe8bdd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v12,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 14
# arguments: #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_alt#26611 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_in_dense#26614 :: FiberTensorFType(ElementLevelFType(fv=False)), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26574 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#26595_alt#26611, ##active#26595_in_dense#26614, #D_bucket_prev#26557, #D_reached#26574, #active#26595, #bucket#26569, #delta#26554, #hi#26573, #lo#26572, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_2bdb47bd8e594af2b15c466e5a0c2f82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v0[v28,v27],Inf)
                    v2[v28,v27] := v1[v28,v27]
                end
            end
        end
        v12 .= Inf
        for v29 = 1:v13
            for v30 = 1:v14
                if !isequal(v0[v30,v29],Inf)
                    for v31 = 1:v20
                        if !isequal((v0[v30,v29] + v3[v31,v30]),Inf)
                            v12[v31,v29] <<min>>= (v0[v30,v29] + v3[v31,v30])
                        end
                    end
                end
            end
        end
        return v4,v5,v2,v12,v0,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 15
# arguments: ##active#26595_alt#26611 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_in_dense#26614 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26574 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#26595_alt#26611, ##active#26595_in_dense#26614, #D_bucket_prev#26557, #D_reached#26574, #active#26595, #bucket#26569, #delta#26554, #hi#26573, #lo#26572, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_c0c92fa568474fd6930eddf9a5c36a67(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        for v27 = 1:v13
            for v28 = 1:v14
                if !isequal(v0[v28,v27],Inf)
                    v2[v28,v27] := v1[v28,v27]
                end
            end
        end
        v12 .= Inf
        for v29 = 1:v13
            for v30 = 1:v14
                if !isequal(v0[v30,v29],Inf)
                    for v31 = 1:v20
                        if !isequal((v0[v30,v29] + v3[v31,v30]),Inf)
                            v12[v31,v29] <<min>>= (v0[v30,v29] + v3[v31,v30])
                        end
                    end
                end
            end
        end
        return v0,v4,v2,v12,v5,v6,v7,v8,v9,v10,v11,v3
    end
end)

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26574 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#26572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26573 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_alt#26611 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_in_dense#26614 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#26571 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26577 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26595_alt#26611, ##active#26595_in_dense#26614, #D_bucket#26556, #D_bucket_prev#26557, #active#26595, #bucket#26569, #condition#26577, #delta#26554, #hi#26573, #lo#26572, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_bd9b9f44ad83489893a65f3f257f725c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v27,v28)
        for v29 = 1:v17
            for v30 = 1:v18
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        v12 .= Inf
        for v31 = 1:v15
            for v32 = 1:v16
                v12[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v32,v31] >= v2[]),(v0[v32,v31] < v3[])),v0[v32,v31],Inf)
            end
        end
        v13 .= 0
        for v33 = 1:v27
            for v34 = 1:v28
                v13[] += !isequal(v12[v34,v33],v4[v34,v33])
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v13[] > 0)
        return v5,v6,v12,v4,v7,v8,v14,v9,v3,v2,v10,v0,v11
    end
end)

# block kernel 17
# arguments: ##active#26595_in_dense#26614 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26595_alt#26611 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26595_in_alt#26619 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26595_alt#26611, ##active#26595_in_alt#26619, #active#26595, #bucket#26569, #delta#26554, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aa7401df555b4d2fb04f1516f6bd5f1d(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 18
# arguments: ##active#26595_alt#26611 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #active#26595, #bucket#26569, #delta#26554, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_18642ba78f5b40fd812d43d033648abd(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v15 = 1:v7
            for v16 = 1:v8
                v6[v16,v15] <<Finch.initwrite(Inf)>>= v0[v16,v15]
            end
        end
        return v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 19
# arguments: #bucket#26569 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#26595 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#26570 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26578 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #active#26595, #bucket#26569, #condition#26578, #delta#26554, #start#26555, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_236878d2017b4d9e92415922350bd9b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v0[] += 1
        v6 .= 0
        for v14 = 1:v8
            for v15 = 1:v9
                v6[] += Finch.and((v1[v15,v14] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v15,v14],Inf))
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v4,v0,v7,v3,v2,v1,v5
    end
end)

# block kernel 20
# arguments: #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#26580 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26591 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#26565, #G_L#26562, #bucket#26579, #condition#26591, #delta#26554, #start#26555, D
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

# block kernel 21
# arguments: #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#26581 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#26556, #G_H#26565, #G_L#26562, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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

# block kernel 22
# arguments: #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#26605 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#26606 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #bucket#26579, #delta#26554, #hi#26583, #init_arg#26605, #init_arg#26606, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_59a557ca8d1d4cef89af8d432e3a07c0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 23
# arguments: #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#26581 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#26621 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#26622 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #init_arg#26621, #init_arg#26622, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_ba9cd47b93ac4af5bd6b772700cf3f43(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v20,v21,v28,v29)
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

# block kernel 24
# arguments: ##active#26596_alt#26620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26623 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26596_alt#26620, ##active#26596_in_dense#26623, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_3e23e2b46514480982305c2973e20b3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= true
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 25
# arguments: #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26596_alt#26620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26623 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#26581 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26596_alt#26620, ##active#26596_in_dense#26623, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_45dfba06aff54cd7b796bcbac869f36a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v22,v23,v28,v29,v30,v31)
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

# block kernel 26
# arguments: #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_nnz#26626 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#26596_use_dense#26624 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26596_to_sparse#26625 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26596_alt#26620, ##active#26596_to_sparse#26625, ##active#26596_use_dense#26624, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_74dd775463544ab39602ea0f4f3b4815(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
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

# block kernel 27
# arguments: #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_use_dense#26624 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#26596_alt#26620, ##active#26596_use_dense#26624, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_93123422dda548e78e143917523c9614(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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

# block kernel 28
# arguments: #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#26596_alt#26620, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_32d22e19591f4244a6eb1631c6957ca0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 29
# arguments: ##active#26596_stored#26627 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26596_alt#26620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_use_dense#26624 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26596_alt#26620, ##active#26596_use_dense#26624, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_dad3e8b247d64844b85d4117faa93b78(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 30
# arguments: ##active#26596_alt#26620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_use_dense#26624 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#26596_alt#26620, ##active#26596_use_dense#26624, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_8e03661645184343a55c23206816b87b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v12[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
            end
        end
        return v0,v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 31
# arguments: ##active#26596_use_dense#26624 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26596_alt#26620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26623 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26596_alt#26620, ##active#26596_in_dense#26623, ##active#26596_use_dense#26624, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_3d51620d49f64a05b88b455efc105999(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v13,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 32
# arguments: #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26623 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#26596_alt#26620, ##active#26596_in_dense#26623, #D_bucket_prev#26557, #D_reached#26584, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_2feff46d4af84b31b55efb970e4ebcbf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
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

# block kernel 33
# arguments: ##active#26596_alt#26620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26623 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#26596_alt#26620, ##active#26596_in_dense#26623, #D_bucket_prev#26557, #D_reached#26584, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_12bb0c240e5b48c3a048bce1bf348c9e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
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

# block kernel 34
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26623 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#26581 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26596_alt#26620, ##active#26596_in_dense#26623, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_07b451fbc74f4c4c818381ef13bca493(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v30,v31)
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

# block kernel 35
# arguments: ##active#26596_in_dense#26623 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_alt#26628 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26596_in_alt#26628, #G_H#26565, #G_L#26562, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_de752c1fcb6a45b7874b4bf953cee1e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 36
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#26607 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#26608 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#26556_prev#26597, #D_bucket#26556, #G_H#26565, #G_L#26562, #bucket#26579, #delta#26554, #init_arg#26607, #init_arg#26608, #start#26555, D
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
    Finch.@finch_kernel function kernel_8f7c7cd0bef14e6eabd8c8ec3923e414(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18,v19)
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

# block kernel 37
# arguments: #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#26587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#26580 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26591 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#26603 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#26604 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#26556_prev#26597, #G_H#26565, #G_L#26562, #active#26598, #bucket#26579, #condition#26591, #delta#26554, #init_arg#26603, #init_arg#26604, #start#26555, D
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
    Finch.@finch_kernel function kernel_7a2b83371eb947f49cd1ed89202d934e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v19,v26,v27)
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

# block kernel 38
# arguments: #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26591 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#26639 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#26640 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#26556_prev#26597, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #condition#26591, #delta#26554, #init_arg#26639, #init_arg#26640, #start#26555, D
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
    Finch.@finch_kernel function kernel_1f6bf910cafe4251bb8aa03c3c82cf2c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v11 .= 0
        v11[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v3,v4,v5,v6,v7,v10,v11,v8,v9
    end
end)

# block kernel 39
# arguments: ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26591 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #condition#26591, #delta#26554, #start#26555, D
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
    Finch.@finch_kernel function kernel_5a9fb5f7a4fb4a6180dcb7eb987bfbea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 40
# arguments: #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#26581 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_1f2b6067c7c4438480033335ef0966e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v27,v28)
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

# block kernel 41
# arguments: #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#26581 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#26630 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#26631 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #init_arg#26630, #init_arg#26631, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_fb3217521b014baf8cda67f8fc741df7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v23,v24,v33,v34,v35,v36)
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

# block kernel 42
# arguments: ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26632 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_in_dense#26632, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_d8c719ae579546688f709cad9d04026f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 43
# arguments: #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26632 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#26581 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_in_dense#26632, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_cec42daeecb54409840ee5999f64a9d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24,v25,v26,v35,v36,v37,v38)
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

# block kernel 44
# arguments: #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_nnz#26635 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#26596_use_dense#26633 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26596_to_sparse#26634 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_to_sparse#26634, ##active#26596_use_dense#26633, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_b27079617be249adb2c0902ae5e11c38(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v34,v35)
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

# block kernel 45
# arguments: #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_use_dense#26633 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_use_dense#26633, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_7468004da16949ec884e0609e9f2d151(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 46
# arguments: #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_a95ea6da54b74787bc32dc353991be92(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

# block kernel 47
# arguments: ##active#26596_stored#26636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_use_dense#26633 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_use_dense#26633, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_7d169187fbf74749a84f2f8afa72cad6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 48
# arguments: ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_use_dense#26633 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_use_dense#26633, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_3303d0c6e84a4cdcb125842adbe7bdbf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                v15[v35,v34] <<Finch.initwrite(Inf)>>= v0[v35,v34]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 49
# arguments: ##active#26596_use_dense#26633 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26632 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_in_dense#26632, ##active#26596_use_dense#26633, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_793d8fc89942498eb20a00cae947daa3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v16,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 50
# arguments: #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26632 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_in_dense#26632, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket_prev#26557, #D_reached#26584, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_ec5fe77c0fba421798cfaf994cf50d55(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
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

# block kernel 51
# arguments: ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26632 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_in_dense#26632, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket_prev#26557, #D_reached#26584, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_6eca3b8df0a34084a59ebcc00ae392a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v24)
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

# block kernel 52
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26632 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#26581 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_in_dense#26632, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_ff759e156c7349feba65dbdd3279e0c4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v37,v38)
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

# block kernel 53
# arguments: ##active#26596_in_dense#26632 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_alt#26637 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_in_alt#26637, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_df6692542c2644a78d92a629770cf498(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 54
# arguments: ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #G_H#26565, #G_L#26562, #active#26596, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_66715c3bbd3547719d535887c0aa9a88(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v12[v28,v27] <<Finch.initwrite(Inf)>>= v0[v28,v27]
            end
        end
        return v1,v2,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 55
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#26587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#26580 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26591 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #condition#26591, #delta#26554, #start#26555, D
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
    Finch.@finch_kernel function kernel_c638fd0b736f46c8a79736ddd5439cc8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22,v31,v32,v33,v34)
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

# block kernel 56
# arguments: #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#26581 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_dc2d8aa5c5af422087e01f26b7f2610a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v30,v31)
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

# block kernel 57
# arguments: #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#26581 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#26630 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#26631 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #init_arg#26630, #init_arg#26631, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_47f3ce5d98174a0d9a85865af5fc1b9e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v24,v25,v36,v37,v38,v39)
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

# block kernel 58
# arguments: ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26632 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_in_dense#26632, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_aa4cdbcb59564782a98a4dab1b6dbd9f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= true
        return v0,v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 59
# arguments: #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26632 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#26581 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_in_dense#26632, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_4a2fc258639f4c6aa50560a076518119(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v26,v27,v38,v39,v40,v41)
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

# block kernel 60
# arguments: #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_nnz#26635 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#26596_use_dense#26633 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26596_to_sparse#26634 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_to_sparse#26634, ##active#26596_use_dense#26633, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_d5f1c3ece2514331a86828d37531d62b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v37,v38)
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

# block kernel 61
# arguments: #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_use_dense#26633 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_use_dense#26633, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_dd7b93c78103488e9a391cfa215615bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

# block kernel 62
# arguments: #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_18d8d16054174d4d857c979f618f8a4e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 63
# arguments: ##active#26596_stored#26636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_use_dense#26633 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_use_dense#26633, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_418d6bd7a9a7439fa7480b8aa416c555(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 64
# arguments: ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_use_dense#26633 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_use_dense#26633, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_72bd01163e6241b690d0a1e3bbd567ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                v16[v38,v37] <<Finch.initwrite(Inf)>>= v0[v38,v37]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 65
# arguments: ##active#26596_use_dense#26633 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26632 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_in_dense#26632, ##active#26596_use_dense#26633, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_143ecea27c8b478faf31a9d27f48e138(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 66
# arguments: #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26632 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_in_dense#26632, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket_prev#26557, #D_reached#26584, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_c2ee3b6f13fc4f57ba4a7777c25c5981(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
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

# block kernel 67
# arguments: ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26632 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_in_dense#26632, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket_prev#26557, #D_reached#26584, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_269aa48245b04f40a7f6b5ef11e76da5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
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

# block kernel 68
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#26584 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#26557 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_dense#26632 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#26581 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26590 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_in_dense#26632, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #D_bucket_prev#26557, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #condition#26590, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_edbd84a01dd14c2a91f7eaa97a626516(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v40,v41)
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

# block kernel 69
# arguments: ##active#26596_in_dense#26632 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26596_in_alt#26637 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26596_alt#26629, ##active#26596_in_alt#26637, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_72a702fe085f4330abddfd7cf7ee0cb1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 70
# arguments: ##active#26596_alt#26629 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #hi#26583, #lo#26582, #start#26555, D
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
    Finch.@finch_kernel function kernel_dfcfe6be66a14cf38dd8071c92e13dc5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                v13[v31,v30] <<Finch.initwrite(Inf)>>= v0[v31,v30]
            end
        end
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 71
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#26582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#26583 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_bucket#26556, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #start#26555, D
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
    Finch.@finch_kernel function kernel_778c6231e55f48dbb446de257dd3b0e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                v13[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v31,v30] >= v1[]),(v0[v31,v30] < v2[])),v0[v31,v30],Inf)
            end
        end
        return v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v0
    end
end)

# block kernel 72
# arguments: ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_nnz#26644 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#26598_use_dense#26642 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26598_to_sparse#26643 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_to_sparse#26643, ##active#26598_use_dense#26642, #D_bucket#26556, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #start#26555, D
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
    Finch.@finch_kernel function kernel_e81d3dcb267145c6a912f38f1764c4e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v29)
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

# block kernel 73
# arguments: #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_use_dense#26642 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_use_dense#26642, #D_bucket#26556, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #start#26555, D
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
    Finch.@finch_kernel function kernel_21f6f5ab7b58475db5f9c40810956733(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 74
# arguments: ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, #D_bucket#26556, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #start#26555, D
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
    Finch.@finch_kernel function kernel_ff64dadefe714384ac7beb397a3e8fe9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 75
# arguments: ##active#26598_stored#26645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_use_dense#26642 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_use_dense#26642, #D_bucket#26556, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #start#26555, D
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
    Finch.@finch_kernel function kernel_34d8d9a8c4fd4a868100ed304a1192a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 76
# arguments: ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_use_dense#26642 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_use_dense#26642, #D_bucket#26556, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #start#26555, D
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
    Finch.@finch_kernel function kernel_ab8106dc69974a2fb58a3c1bf7e26f81(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                v11[v29,v28] <<Finch.initwrite(Inf)>>= v0[v29,v28]
            end
        end
        return v1,v0,v2,v3,v4,v5,v6,v11,v7,v8,v9,v10
    end
end)

# block kernel 77
# arguments: ##active#26598_use_dense#26642 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_in_dense#26641, ##active#26598_use_dense#26642, #D_bucket#26556, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #start#26555, D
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
    Finch.@finch_kernel function kernel_9cf858910dcd40599a1078dfa699d11e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 78
# arguments: #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#26587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_reached_heavy#26587, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #start#26555, D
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
    Finch.@finch_kernel function kernel_d150429d548845069ade7baf43988f5d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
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

# block kernel 79
# arguments: ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#26556 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#26587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #D_reached_heavy#26587, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #delta#26554, #start#26555, D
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
    Finch.@finch_kernel function kernel_7f73ab85b55e46a9a270fe0a950eaeed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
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

# block kernel 80
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#26587 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#26579 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#26555 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#26554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#26556_prev#26597 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_alt#26638 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#26565 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#26562 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26596 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26598 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#26580 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26591 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#26556_prev#26597, ##active#26598_alt#26638, ##active#26598_in_dense#26641, #G_H#26565, #G_L#26562, #active#26596, #active#26598, #bucket#26579, #condition#26591, #delta#26554, #start#26555, D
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
    Finch.@finch_kernel function kernel_0bc324a0ddaa41b2ba117559603210f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 81
# arguments: ##active#26598_in_dense#26641 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26598_in_alt#26646 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26598_in_alt#26646, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_51ebdf984f7d433d8683630f2425588a(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 82
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#26674 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#26674, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2e0f94b318964c5db05a2722439d82a6(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 83
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26599 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#26609 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#26610 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#26599, #init_arg#26609, #init_arg#26610, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_a037e3e1c89142cab7da1717b64288a4(v0,v1,v2,v3,v4,v5,v6)
        v2 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v2[v12,v11] <<Finch.initwrite(Inf)>>= v0[v12,v11]
            end
        end
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v3,v4,v0,v1
    end
end)

# block kernel 84
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26600 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26599 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#26648 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#26649 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#26599, #init_arg#26648, #init_arg#26649, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = 1
        v8 = 1
        v10 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_8ef59bd34f904dccb55527892bc69795(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v15,v16)
        v4 .= Inf
        for v17 = 1:v7
            for v18 = 1:v8
                if !isequal(v0[v18,v17],Inf)
                    for v19 = 1:v10
                        v4[v19,v17] <<min>>= (v0[v18,v17] + v1[v19,v18])
                    end
                end
            end
        end
        for v20 = 1:v15
            for v21 = 1:v16
                v0[v21,v20] <<min>>= v4[v21,v20]
            end
        end
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v2,1)
        return v3,v5,v6,v0,v1
    end
end)

# block kernel 85
# arguments: ##active#26600_alt#26647 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26599 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_in_dense#26650 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#26665 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26600_alt#26647, ##active#26600_in_dense#26650, #D_prev#26599, #changed#26665, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_db2ef5105bb44823a93caa1f1360c837(v0,v1,v2,v3,v4,v5)
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= true
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 86
# arguments: #D_prev#26599 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_alt#26647 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_in_dense#26650 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#26600 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#26656 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26600_alt#26647, ##active#26600_in_dense#26650, #D_prev#26599, #active#26600, #changed#26656, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v13 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_d09f25c22dfa474e8e18751a48bdf4c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v13,v16,v17,v18,v19)
        v5 .= Inf
        for v20 = 1:v8
            for v21 = 1:v9
                v5[v21,v20] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21,v20],v1[v21,v20]),v1[v21,v20],Inf)
            end
        end
        for v22 = 1:v16
            for v23 = 1:v17
                if !isequal(v5[v23,v22],Inf)
                    v0[v23,v22] := v1[v23,v22]
                end
            end
        end
        v6 .= Inf
        for v24 = 1:v16
            for v25 = 1:v17
                if !isequal(v5[v25,v24],Inf)
                    for v26 = 1:v13
                        v6[v26,v24] <<min>>= (v5[v25,v24] + v2[v26,v25])
                    end
                end
            end
        end
        for v27 = 1:v18
            for v28 = 1:v19
                v1[v28,v27] <<min>>= v6[v28,v27]
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v3,v4,v0,v5,v7,v1,v2
    end
end)

# block kernel 87
# arguments: #D_prev#26599 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_alt#26647 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_in_dense#26650 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#26600 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26599_prev#26657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#26599_prev#26657, ##active#26600_alt#26647, ##active#26600_in_dense#26650, #D_prev#26599, #active#26600, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_b0619eaab1aa414e86e8e92f4d0edaba(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
            end
        end
        return v6,v1,v2,v0,v3,v4,v5
    end
end)

# block kernel 88
# arguments: #D_prev#26599 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26599_prev#26657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_alt#26647 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26600 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_nnz#26653 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#26600_use_dense#26651 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#26600_to_sparse#26652 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#26599_prev#26657, ##active#26600_alt#26647, ##active#26600_to_sparse#26652, ##active#26600_use_dense#26651, #D_prev#26599, #active#26600, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_0fa16b7bce10424c9312612b018c8f70(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v19,v20)
        v5 .= Inf
        for v21 = 1:v9
            for v22 = 1:v10
                v5[v22,v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v22,v21],v1[v22,v21]),v1[v22,v21],Inf)
            end
        end
        v6 .= 0
        for v23 = 1:v19
            for v24 = 1:v20
                v6[] += !isequal(v5[v24,v23],Inf)
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > (0.1 * (finch_size(v5,0) * finch_size(v5,1))))
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v7[])
        return v2,v3,v8,v7,v0,v5,v1,v4
    end
end)

# block kernel 89
# arguments: #active#26600 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26599_prev#26657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_use_dense#26651 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#26599 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_alt#26647 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#26599_prev#26657, ##active#26600_alt#26647, ##active#26600_use_dense#26651, #D_prev#26599, #active#26600, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_5fc8bcb360e74b58a6cf1e69af4abb4d(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                if !isequal(v0[v20,v19],Inf)
                    v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
                end
            end
        end
        return v1,v6,v2,v3,v0,v4,v5
    end
end)

# block kernel 90
# arguments: #D_prev#26599 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26599_prev#26657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26600 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_alt#26647 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#26599_prev#26657, ##active#26600_alt#26647, #D_prev#26599, #active#26600, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_1bb589e48cd84e3eac1cc9a6afcad60e(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= Inf
        for v18 = 1:v6
            for v19 = 1:v7
                if !isequal(ifelse(!isequal(v0[v19,v18],v1[v19,v18]),v1[v19,v18],Inf),Inf)
                    v5[v19,v18] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v19,v18],v1[v19,v18]),v1[v19,v18],Inf)
                end
            end
        end
        return v2,v5,v0,v3,v1,v4
    end
end)

# block kernel 91
# arguments: ##active#26600_stored#26654 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#26600_alt#26647 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26599_prev#26657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26599 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26600 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_use_dense#26651 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#26599_prev#26657, ##active#26600_alt#26647, ##active#26600_use_dense#26651, #D_prev#26599, #active#26600, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b6b4f91daa7b479ba4ebcc88676f4cf5(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v1,v7,v3,v4,v5,v6
    end
end)

# block kernel 92
# arguments: ##active#26600_alt#26647 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26599_prev#26657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_use_dense#26651 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#26599 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#26600 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#26599_prev#26657, ##active#26600_alt#26647, ##active#26600_use_dense#26651, #D_prev#26599, #active#26600, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_f63e5104a4a74e42a2bc4543e9be4458(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v6[v20,v19] <<Finch.initwrite(Inf)>>= v0[v20,v19]
            end
        end
        return v1,v0,v2,v3,v6,v4,v5
    end
end)

# block kernel 93
# arguments: ##active#26600_use_dense#26651 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#26599_prev#26657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_alt#26647 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26599 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#26600 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_in_dense#26650 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#26599_prev#26657, ##active#26600_alt#26647, ##active#26600_in_dense#26650, ##active#26600_use_dense#26651, #D_prev#26599, #active#26600, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_87bcebc549fa4b0ba88f8c85ae1e66e7(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v7,v0,v3,v4,v5,v6
    end
end)

# block kernel 94
# arguments: #active#26600 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26599 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26599_prev#26657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_alt#26647 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_in_dense#26650 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#26599_prev#26657, ##active#26600_alt#26647, ##active#26600_in_dense#26650, #D_prev#26599, #active#26600, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_47542391ea3a44a6806b2a459cf80939(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        for v22 = 1:v8
            for v23 = 1:v9
                if !isequal(v0[v23,v22],Inf)
                    v2[v23,v22] := v1[v23,v22]
                end
            end
        end
        v7 .= Inf
        for v24 = 1:v8
            for v25 = 1:v9
                if !isequal(v0[v25,v24],Inf)
                    for v26 = 1:v15
                        v7[v26,v24] <<min>>= (v0[v25,v24] + v3[v26,v25])
                    end
                end
            end
        end
        return v4,v5,v6,v2,v0,v1,v7,v3
    end
end)

# block kernel 95
# arguments: ##active#26600_alt#26647 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26599 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26599_prev#26657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_in_dense#26650 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#26600 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#26599_prev#26657, ##active#26600_alt#26647, ##active#26600_in_dense#26650, #D_prev#26599, #active#26600, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_d0915070eae540afb9f81b6f98a30a8d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        for v22 = 1:v8
            for v23 = 1:v9
                if !isequal(v0[v23,v22],Inf)
                    v2[v23,v22] := v1[v23,v22]
                end
            end
        end
        v7 .= Inf
        for v24 = 1:v8
            for v25 = 1:v9
                if !isequal(v0[v25,v24],Inf)
                    for v26 = 1:v15
                        v7[v26,v24] <<min>>= (v0[v25,v24] + v3[v26,v25])
                    end
                end
            end
        end
        return v4,v0,v5,v2,v6,v1,v7,v3
    end
end)

# block kernel 96
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#26599 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26599_prev#26657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_alt#26647 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_in_dense#26650 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#26600 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#26599_changed#26660 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#26664 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#26656 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26600_alt#26647, ##active#26600_in_dense#26650, #D_prev#26599, #active#26600, #changed#26656, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v13 = 1
        v14 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_7ee8b464c35943338e813eac208f5919(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v25 = 1:v13
            for v26 = 1:v14
                v0[v26,v25] <<min>>= v1[v26,v25]
            end
        end
        v8 .= false
        for v27 = 1:v15
            for v28 = 1:v16
                v8[] |= !isequal(v2[v28,v27],v3[v28,v27])
            end
        end
        v9 .= false
        for v29 = 1:v11
            for v30 = 1:v12
                v9[] |= !isequal(v0[v30,v29],v2[v30,v29])
            end
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= Finch.or(v8[],v9[])
        return v4,v5,v2,v6,v10,v0,v7
    end
end)

# block kernel 97
# arguments: ##active#26600_in_dense#26650 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#26600_in_alt#26655 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#26600_in_alt#26655, D
# reuses kernel_51ebdf984f7d433d8683630f2425588a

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
    local D, _ok_26593, _condition_26594, _delta_26554, _start_26555, _init_arg_26558, _init_arg_26559, _D_bucket_26556, _ok_26568, _condition_26592, _bucket_26569, _remaining_26570, _condition_26578, _init_arg_26601, _init_arg_26602, _active_26595, _lo_26572, _hi_26573, _count_26571, _condition_26577, _D_bucket_prev_26557, _D_reached_26574, _init_arg_26612, _init_arg_26613, __active_26595_alt_26611, __active_26595_in_dense_26614, __active_26595_nnz_26617, __active_26595_use_dense_26615, __active_26595_to_sparse_26616, __active_26595_stored_26618, __active_26595_in_alt_26619, _G_L_26562, _G_H_26565, _bucket_26579, _remaining_26580, _condition_26591, _lo_26582, _hi_26583, _count_26581, _condition_26590, _init_arg_26605, _init_arg_26606, _active_26596, _D_reached_26584, _init_arg_26621, _init_arg_26622, __active_26596_alt_26620, __active_26596_in_dense_26623, __active_26596_nnz_26626, __active_26596_use_dense_26624, __active_26596_to_sparse_26625, __active_26596_stored_26627, __active_26596_in_alt_26628, __D_bucket_26556_prev_26597, _init_arg_26607, _init_arg_26608, _active_26598, _D_reached_heavy_26587, _init_arg_26603, _init_arg_26604, _init_arg_26639, _init_arg_26640, __active_26598_alt_26638, __active_26598_in_dense_26641, _init_arg_26630, _init_arg_26631, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26596_nnz_26635, __active_26596_use_dense_26633, __active_26596_to_sparse_26634, __active_26596_stored_26636, __active_26596_in_alt_26637, __active_26598_nnz_26644, __active_26598_use_dense_26642, __active_26598_to_sparse_26643, __active_26598_stored_26645, __active_26598_in_alt_26646, _changed_26674, _D_prev_26599, _init_arg_26609, _init_arg_26610, _active_26600, D_new, _init_arg_26648, _init_arg_26649, __active_26600_alt_26647, __active_26600_in_dense_26650, _changed_26665, _changed_26656, __D_prev_26599_prev_26657, __active_26600_nnz_26653, __active_26600_use_dense_26651, __active_26600_to_sparse_26652, __active_26600_stored_26654, __D_prev_26599_changed_26660, _D_changed_26664, __active_26600_in_alt_26655
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_26593 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_26594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_26594, D, G, ) = kernel_409c7afab1ee4f419de2b0be577b5309(S, G, D, _ok_26593, _condition_26594, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_26593 = glam_release!(_ok_26593, glam_args)
    if _condition_26594[]
        _condition_26594 = glam_release!(_condition_26594, glam_args)
        _delta_26554 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_26555 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_26558 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _init_arg_26559 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        (_delta_26554, _init_arg_26558, _init_arg_26559, _start_26555, D, G, ) = kernel_14766a7b0e9a4f07b25a876c555dd268(D, G, _delta_26554, _start_26555, _init_arg_26558, _init_arg_26559, finch_size(D, 0), finch_size(D, 1))
        _D_bucket_26556 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_26558[]) * Int(_init_arg_26559[]))), Int(_init_arg_26559[])), Int(_init_arg_26558[])))
        _init_arg_26558 = glam_release!(_init_arg_26558, glam_args)
        _init_arg_26559 = glam_release!(_init_arg_26559, glam_args)
        _ok_26568 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_26592 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_26556, _condition_26592, _delta_26554, _start_26555, D, G, ) = kernel_8349072688e745c0a48b640cecab7287(G, _delta_26554, _D_bucket_26556, _start_26555, D, _ok_26568, _condition_26592, finch_size(G, 0), finch_size(G, 1))
        _ok_26568 = glam_release!(_ok_26568, glam_args)
        if _condition_26592[]
            _condition_26592 = glam_release!(_condition_26592, glam_args)
            _bucket_26569 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_26570 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_26578 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_26601 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_26602 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_bucket_26569, _condition_26578, _delta_26554, _init_arg_26601, _init_arg_26602, _start_26555, D, G, ) = kernel_b3052e7379e844869e50f1ae2bdeeee2(_D_bucket_26556, _delta_26554, _start_26555, D, G, _bucket_26569, _remaining_26570, _condition_26578, _init_arg_26601, _init_arg_26602)
            _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
            _remaining_26570 = glam_release!(_remaining_26570, glam_args)
            _active_26595 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_26601[]) * Int(_init_arg_26602[]))), Int(_init_arg_26602[])), Int(_init_arg_26601[])))
            _init_arg_26601 = glam_release!(_init_arg_26601, glam_args)
            _init_arg_26602 = glam_release!(_init_arg_26602, glam_args)
            while _condition_26578[]
                _condition_26578 = glam_release!(_condition_26578, glam_args)
                _lo_26572 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_26573 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_26556 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_26571 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_26577 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_26556, _active_26595, _bucket_26569, _condition_26577, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, ) = kernel_8cfad987ca9a4f40b235abba93480975(_start_26555, _bucket_26569, _delta_26554, D, _active_26595, G, _lo_26572, _hi_26573, _D_bucket_26556, _count_26571, _condition_26577, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1))
                _count_26571 = glam_release!(_count_26571, glam_args)
                while _condition_26577[]
                    _condition_26577 = glam_release!(_condition_26577, glam_args)
                    _D_bucket_prev_26557 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), ))
                    _D_reached_26574 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), ))
                    _count_26571 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_26577 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_26612 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_26613 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _D_bucket_prev_26557, _D_bucket_26556 = _D_bucket_26556, _D_bucket_prev_26557
                    (_D_bucket_26556, _D_bucket_prev_26557, _active_26595, _bucket_26569, _condition_26577, _delta_26554, _hi_26573, _init_arg_26612, _init_arg_26613, _lo_26572, _start_26555, D, G, ) = kernel_d75b797e245c43919bcf8997eb8bf92e(_D_bucket_26556, G, D, _lo_26572, _hi_26573, _active_26595, _bucket_26569, _delta_26554, _start_26555, _D_bucket_prev_26557, _D_reached_26574, _count_26571, _condition_26577, _init_arg_26612, _init_arg_26613, finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), finch_size(_D_reached_26574, 0), finch_size(_D_reached_26574, 1))
                    _D_reached_26574 = glam_release!(_D_reached_26574, glam_args)
                    _count_26571 = glam_release!(_count_26571, glam_args)
                    __active_26595_alt_26611 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_26612[]) * Int(_init_arg_26613[]))), Int(_init_arg_26613[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_26612[]) + 1)), zeros(Bool, Int(_init_arg_26612[]) * Int(_init_arg_26613[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_26612[])))
                    _init_arg_26612 = glam_release!(_init_arg_26612, glam_args)
                    _init_arg_26613 = glam_release!(_init_arg_26613, glam_args)
                    __active_26595_in_dense_26614 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_26595_alt_26611, __active_26595_in_dense_26614, _D_bucket_26556, _D_bucket_prev_26557, _active_26595, _bucket_26569, _condition_26577, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, ) = kernel_8ed6a732f0124323a5242095aa581110(__active_26595_alt_26611, _D_bucket_26556, _D_bucket_prev_26557, _active_26595, _bucket_26569, _condition_26577, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, __active_26595_in_dense_26614)
                    while _condition_26577[]
                        _condition_26577 = glam_release!(_condition_26577, glam_args)
                        _active_26595 = glam_release!(_active_26595, glam_args)
                        _active_26595 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                        _D_reached_26574 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                        _count_26571 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_26577 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_26595_alt_26611, __active_26595_in_dense_26614, _D_bucket_26556, _D_bucket_prev_26557, _active_26595, _bucket_26569, _condition_26577, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, ) = kernel_542bdbb04b154599b429f55ef46542e8(_D_bucket_prev_26557, _D_bucket_26556, G, D, _lo_26572, _hi_26573, __active_26595_alt_26611, __active_26595_in_dense_26614, _bucket_26569, _delta_26554, _start_26555, _active_26595, _D_reached_26574, _count_26571, _condition_26577, finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_26595, 0), finch_size(_active_26595, 1), finch_size(_D_reached_26574, 0), finch_size(_D_reached_26574, 1))
                        _D_reached_26574 = glam_release!(_D_reached_26574, glam_args)
                        _count_26571 = glam_release!(_count_26571, glam_args)
                        while _condition_26577[]
                            _condition_26577 = glam_release!(_condition_26577, glam_args)
                            if __active_26595_in_dense_26614[]
                                __active_26595_in_dense_26614 = glam_release!(__active_26595_in_dense_26614, glam_args)
                                _active_26595 = glam_release!(_active_26595, glam_args)
                                _active_26595 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                                __active_26595_nnz_26617 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_26595_use_dense_26615 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_26595_to_sparse_26616 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_26595_alt_26611, __active_26595_to_sparse_26616, __active_26595_use_dense_26615, _D_bucket_26556, _D_bucket_prev_26557, _active_26595, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, ) = kernel_890842b76e6b4e67b6e6bc647ddcaf4c(_D_bucket_prev_26557, _D_bucket_26556, __active_26595_alt_26611, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, _active_26595, __active_26595_nnz_26617, __active_26595_use_dense_26615, __active_26595_to_sparse_26616, finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), finch_size(_active_26595, 0), finch_size(_active_26595, 1))
                                __active_26595_nnz_26617 = glam_release!(__active_26595_nnz_26617, glam_args)
                                if __active_26595_to_sparse_26616[]
                                    __active_26595_to_sparse_26616 = glam_release!(__active_26595_to_sparse_26616, glam_args)
                                    __active_26595_alt_26611 = glam_release!(__active_26595_alt_26611, glam_args)
                                    __active_26595_alt_26611 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_26595, 0), finch_size(_active_26595, 1), ))
                                    (__active_26595_alt_26611, __active_26595_use_dense_26615, _D_bucket_26556, _D_bucket_prev_26557, _active_26595, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, ) = kernel_7574ba3e7e9d42a7bd7ead535ecd7b7d(_active_26595, __active_26595_use_dense_26615, _D_bucket_26556, _D_bucket_prev_26557, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, __active_26595_alt_26611, finch_size(_active_26595, 0), finch_size(_active_26595, 1))
                                else
                                    __active_26595_to_sparse_26616 = glam_release!(__active_26595_to_sparse_26616, glam_args)
                                end
                            else
                                __active_26595_in_dense_26614 = glam_release!(__active_26595_in_dense_26614, glam_args)
                                __active_26595_alt_26611 = glam_release!(__active_26595_alt_26611, glam_args)
                                __active_26595_alt_26611 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                                (__active_26595_alt_26611, _D_bucket_26556, _D_bucket_prev_26557, _active_26595, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, ) = kernel_e600017722bb4a72a9b114232fffa4f9(_D_bucket_prev_26557, _D_bucket_26556, _active_26595, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, __active_26595_alt_26611, finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1))
                                __active_26595_stored_26618 = glam_dimension_size(__active_26595_alt_26611, 1)
                                __active_26595_use_dense_26615 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_26595_alt_26611, __active_26595_use_dense_26615, _D_bucket_26556, _D_bucket_prev_26557, _active_26595, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, ) = kernel_7ba2dbf8e3a64dbbabcc89c6b475048f(__active_26595_stored_26618, __active_26595_alt_26611, _D_bucket_26556, _D_bucket_prev_26557, _active_26595, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, __active_26595_use_dense_26615)
                                __active_26595_stored_26618 = glam_release!(__active_26595_stored_26618, glam_args)
                                if __active_26595_use_dense_26615[]
                                    _active_26595 = glam_release!(_active_26595, glam_args)
                                    _active_26595 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_26595_alt_26611, 0), finch_size(__active_26595_alt_26611, 1), ))
                                    (__active_26595_alt_26611, __active_26595_use_dense_26615, _D_bucket_26556, _D_bucket_prev_26557, _active_26595, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, ) = kernel_6e90454f3baf4cc29398e418ce38486d(__active_26595_alt_26611, __active_26595_use_dense_26615, _D_bucket_26556, _D_bucket_prev_26557, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, _active_26595, finch_size(__active_26595_alt_26611, 0), finch_size(__active_26595_alt_26611, 1))
                                end
                            end
                            __active_26595_in_dense_26614 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_26595_alt_26611, __active_26595_in_dense_26614, __active_26595_use_dense_26615, _D_bucket_26556, _D_bucket_prev_26557, _active_26595, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, ) = kernel_bafc35a291e548cd844399b08fbe8bdd(__active_26595_use_dense_26615, __active_26595_alt_26611, _D_bucket_26556, _D_bucket_prev_26557, _active_26595, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, __active_26595_in_dense_26614)
                            if __active_26595_use_dense_26615[]
                                __active_26595_use_dense_26615 = glam_release!(__active_26595_use_dense_26615, glam_args)
                                _D_reached_26574 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_26595, 0), finch_size(G, 1), ))
                                (__active_26595_alt_26611, __active_26595_in_dense_26614, _D_bucket_prev_26557, _D_reached_26574, _active_26595, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, ) = kernel_2bdb47bd8e594af2b15c466e5a0c2f82(_active_26595, _D_bucket_26556, _D_bucket_prev_26557, G, __active_26595_alt_26611, __active_26595_in_dense_26614, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, _D_reached_26574, finch_size(_active_26595, 0), finch_size(_active_26595, 1), finch_size(G, 1))
                                _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                            else
                                __active_26595_use_dense_26615 = glam_release!(__active_26595_use_dense_26615, glam_args)
                                _D_reached_26574 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_26595_alt_26611, 0), finch_size(G, 1), ))
                                (__active_26595_alt_26611, __active_26595_in_dense_26614, _D_bucket_prev_26557, _D_reached_26574, _active_26595, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, ) = kernel_c0c92fa568474fd6930eddf9a5c36a67(__active_26595_alt_26611, _D_bucket_26556, _D_bucket_prev_26557, G, __active_26595_in_dense_26614, _active_26595, _bucket_26569, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, _D_reached_26574, finch_size(__active_26595_alt_26611, 0), finch_size(__active_26595_alt_26611, 1), finch_size(G, 1))
                                _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                            end
                            _D_bucket_26556 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_26571 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_26577 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_26595_alt_26611, __active_26595_in_dense_26614, _D_bucket_26556, _D_bucket_prev_26557, _active_26595, _bucket_26569, _condition_26577, _delta_26554, _hi_26573, _lo_26572, _start_26555, D, G, ) = kernel_bd9b9f44ad83489893a65f3f257f725c(D, _D_reached_26574, _lo_26572, _hi_26573, _D_bucket_prev_26557, __active_26595_alt_26611, __active_26595_in_dense_26614, _active_26595, _bucket_26569, _delta_26554, _start_26555, G, _D_bucket_26556, _count_26571, _condition_26577, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_26574, 0), finch_size(_D_reached_26574, 1), finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1))
                            _D_reached_26574 = glam_release!(_D_reached_26574, glam_args)
                            _count_26571 = glam_release!(_count_26571, glam_args)
                        end
                        _condition_26577 = glam_release!(_condition_26577, glam_args)
                        break
                    end
                    _condition_26577 = glam_release!(_condition_26577, glam_args)
                    __active_26595_in_alt_26619 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_26595_alt_26611, __active_26595_in_alt_26619, _active_26595, _bucket_26569, _delta_26554, _start_26555, D, G, ) = kernel_aa7401df555b4d2fb04f1516f6bd5f1d(__active_26595_in_dense_26614, __active_26595_alt_26611, _active_26595, _bucket_26569, _delta_26554, _start_26555, D, G, __active_26595_in_alt_26619)
                    __active_26595_in_dense_26614 = glam_release!(__active_26595_in_dense_26614, glam_args)
                    _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                    _D_bucket_prev_26557 = glam_release!(_D_bucket_prev_26557, glam_args)
                    _hi_26573 = glam_release!(_hi_26573, glam_args)
                    _lo_26572 = glam_release!(_lo_26572, glam_args)
                    if __active_26595_in_alt_26619[]
                        __active_26595_in_alt_26619 = glam_release!(__active_26595_in_alt_26619, glam_args)
                        _active_26595 = glam_release!(_active_26595, glam_args)
                        _active_26595 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_26595_alt_26611, 0), finch_size(__active_26595_alt_26611, 1), ))
                        (_active_26595, _bucket_26569, _delta_26554, _start_26555, D, G, ) = kernel_18642ba78f5b40fd812d43d033648abd(__active_26595_alt_26611, _bucket_26569, _delta_26554, _start_26555, D, G, _active_26595, finch_size(__active_26595_alt_26611, 0), finch_size(__active_26595_alt_26611, 1))
                        __active_26595_alt_26611 = glam_release!(__active_26595_alt_26611, glam_args)
                    else
                        __active_26595_in_alt_26619 = glam_release!(__active_26595_in_alt_26619, glam_args)
                        __active_26595_alt_26611 = glam_release!(__active_26595_alt_26611, glam_args)
                    end
                    break
                end
                _condition_26577 = glam_release!(_condition_26577, glam_args)
                _remaining_26570 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_26578 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_active_26595, _bucket_26569, _condition_26578, _delta_26554, _start_26555, D, G, ) = kernel_236878d2017b4d9e92415922350bd9b5(_bucket_26569, D, _start_26555, _delta_26554, _active_26595, G, _remaining_26570, _condition_26578, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                _hi_26573 = glam_release!(_hi_26573, glam_args)
                _lo_26572 = glam_release!(_lo_26572, glam_args)
                _remaining_26570 = glam_release!(_remaining_26570, glam_args)
            end
            _condition_26578 = glam_release!(_condition_26578, glam_args)
            _active_26595 = glam_release!(_active_26595, glam_args)
            _bucket_26569 = glam_release!(_bucket_26569, glam_args)
            _delta_26554 = glam_release!(_delta_26554, glam_args)
            _start_26555 = glam_release!(_start_26555, glam_args)
        else
            _condition_26592 = glam_release!(_condition_26592, glam_args)
            _G_L_26562 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_26565 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_26579 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_26580 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_26591 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_26565, _G_L_26562, _bucket_26579, _condition_26591, _delta_26554, _start_26555, D, ) = kernel_613dfca938784def89002218b759f794(_delta_26554, G, _start_26555, D, _G_L_26562, _G_H_26565, _bucket_26579, _remaining_26580, _condition_26591, finch_size(G, 0), finch_size(G, 1))
            _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
            _remaining_26580 = glam_release!(_remaining_26580, glam_args)
            while _condition_26591[]
                _condition_26591 = glam_release!(_condition_26591, glam_args)
                _lo_26582 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_26583 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_26556 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_26581 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_26590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_26556, _G_H_26565, _G_L_26562, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_f392e09281944353a23cc250a3b7c7eb(_start_26555, _bucket_26579, _delta_26554, D, _G_H_26565, _G_L_26562, _lo_26582, _hi_26583, _D_bucket_26556, _count_26581, _condition_26590, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1))
                _count_26581 = glam_release!(_count_26581, glam_args)
                while _condition_26590[]
                    _condition_26590 = glam_release!(_condition_26590, glam_args)
                    _D_bucket_prev_26557 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), ))
                    _init_arg_26605 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_26606 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _bucket_26579, _delta_26554, _hi_26583, _init_arg_26605, _init_arg_26606, _lo_26582, _start_26555, D, ) = kernel_59a557ca8d1d4cef89af8d432e3a07c0(_D_bucket_26556, _G_H_26565, _G_L_26562, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _D_bucket_prev_26557, _init_arg_26605, _init_arg_26606, finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1))
                    _active_26596 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_26605[]) * Int(_init_arg_26606[]))), Int(_init_arg_26606[])), Int(_init_arg_26605[])))
                    _init_arg_26605 = glam_release!(_init_arg_26605, glam_args)
                    _init_arg_26606 = glam_release!(_init_arg_26606, glam_args)
                    _D_reached_26584 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), ))
                    _count_26581 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_26590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _init_arg_26621 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _init_arg_26622 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (_D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _init_arg_26621, _init_arg_26622, _lo_26582, _start_26555, D, ) = kernel_ba9cd47b93ac4af5bd6b772700cf3f43(_D_bucket_26556, _G_L_26562, D, _lo_26582, _hi_26583, _D_bucket_prev_26557, _active_26596, _G_H_26565, _bucket_26579, _delta_26554, _start_26555, _D_reached_26584, _count_26581, _condition_26590, _init_arg_26621, _init_arg_26622, finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), finch_size(_G_L_26562, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_26584, 0), finch_size(_D_reached_26584, 1))
                    _D_reached_26584 = glam_release!(_D_reached_26584, glam_args)
                    _active_26596 = glam_release!(_active_26596, glam_args)
                    _count_26581 = glam_release!(_count_26581, glam_args)
                    __active_26596_alt_26620 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_26621[]) * Int(_init_arg_26622[]))), Int(_init_arg_26622[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_26621[]) + 1)), zeros(Bool, Int(_init_arg_26621[]) * Int(_init_arg_26622[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_26621[])))
                    _init_arg_26621 = glam_release!(_init_arg_26621, glam_args)
                    _init_arg_26622 = glam_release!(_init_arg_26622, glam_args)
                    __active_26596_in_dense_26623 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_26596_alt_26620, __active_26596_in_dense_26623, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_3e23e2b46514480982305c2973e20b3f(__active_26596_alt_26620, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_in_dense_26623)
                    while _condition_26590[]
                        _condition_26590 = glam_release!(_condition_26590, glam_args)
                        _active_26596 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                        _D_reached_26584 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                        _count_26581 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_26590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_26596_alt_26620, __active_26596_in_dense_26623, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_45dfba06aff54cd7b796bcbac869f36a(_D_bucket_prev_26557, _D_bucket_26556, _G_L_26562, D, _lo_26582, _hi_26583, __active_26596_alt_26620, __active_26596_in_dense_26623, _G_H_26565, _bucket_26579, _delta_26554, _start_26555, _active_26596, _D_reached_26584, _count_26581, _condition_26590, finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), finch_size(_G_L_26562, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_26596, 0), finch_size(_active_26596, 1), finch_size(_D_reached_26584, 0), finch_size(_D_reached_26584, 1))
                        _D_reached_26584 = glam_release!(_D_reached_26584, glam_args)
                        _count_26581 = glam_release!(_count_26581, glam_args)
                        while _condition_26590[]
                            _condition_26590 = glam_release!(_condition_26590, glam_args)
                            if __active_26596_in_dense_26623[]
                                __active_26596_in_dense_26623 = glam_release!(__active_26596_in_dense_26623, glam_args)
                                _active_26596 = glam_release!(_active_26596, glam_args)
                                _active_26596 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                                __active_26596_nnz_26626 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __active_26596_use_dense_26624 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_26596_to_sparse_26625 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_26596_alt_26620, __active_26596_to_sparse_26625, __active_26596_use_dense_26624, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_74dd775463544ab39602ea0f4f3b4815(_D_bucket_prev_26557, _D_bucket_26556, __active_26596_alt_26620, _G_H_26565, _G_L_26562, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _active_26596, __active_26596_nnz_26626, __active_26596_use_dense_26624, __active_26596_to_sparse_26625, finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), finch_size(_active_26596, 0), finch_size(_active_26596, 1))
                                __active_26596_nnz_26626 = glam_release!(__active_26596_nnz_26626, glam_args)
                                if __active_26596_to_sparse_26625[]
                                    __active_26596_to_sparse_26625 = glam_release!(__active_26596_to_sparse_26625, glam_args)
                                    __active_26596_alt_26620 = glam_release!(__active_26596_alt_26620, glam_args)
                                    __active_26596_alt_26620 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_26596, 0), finch_size(_active_26596, 1), ))
                                    (__active_26596_alt_26620, __active_26596_use_dense_26624, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_93123422dda548e78e143917523c9614(_active_26596, __active_26596_use_dense_26624, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_alt_26620, finch_size(_active_26596, 0), finch_size(_active_26596, 1))
                                else
                                    __active_26596_to_sparse_26625 = glam_release!(__active_26596_to_sparse_26625, glam_args)
                                end
                            else
                                __active_26596_in_dense_26623 = glam_release!(__active_26596_in_dense_26623, glam_args)
                                __active_26596_alt_26620 = glam_release!(__active_26596_alt_26620, glam_args)
                                __active_26596_alt_26620 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                                (__active_26596_alt_26620, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_32d22e19591f4244a6eb1631c6957ca0(_D_bucket_prev_26557, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_alt_26620, finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1))
                                __active_26596_stored_26627 = glam_dimension_size(__active_26596_alt_26620, 1)
                                __active_26596_use_dense_26624 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__active_26596_alt_26620, __active_26596_use_dense_26624, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_dad3e8b247d64844b85d4117faa93b78(__active_26596_stored_26627, __active_26596_alt_26620, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_use_dense_26624)
                                __active_26596_stored_26627 = glam_release!(__active_26596_stored_26627, glam_args)
                                if __active_26596_use_dense_26624[]
                                    _active_26596 = glam_release!(_active_26596, glam_args)
                                    _active_26596 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_26596_alt_26620, 0), finch_size(__active_26596_alt_26620, 1), ))
                                    (__active_26596_alt_26620, __active_26596_use_dense_26624, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_8e03661645184343a55c23206816b87b(__active_26596_alt_26620, __active_26596_use_dense_26624, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _active_26596, finch_size(__active_26596_alt_26620, 0), finch_size(__active_26596_alt_26620, 1))
                                end
                            end
                            __active_26596_in_dense_26623 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_26596_alt_26620, __active_26596_in_dense_26623, __active_26596_use_dense_26624, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_3d51620d49f64a05b88b455efc105999(__active_26596_use_dense_26624, __active_26596_alt_26620, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_in_dense_26623)
                            if __active_26596_use_dense_26624[]
                                __active_26596_use_dense_26624 = glam_release!(__active_26596_use_dense_26624, glam_args)
                                _D_reached_26584 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_26596, 0), finch_size(_G_L_26562, 1), ))
                                (__active_26596_alt_26620, __active_26596_in_dense_26623, _D_bucket_prev_26557, _D_reached_26584, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_2feff46d4af84b31b55efb970e4ebcbf(_active_26596, _D_bucket_26556, _D_bucket_prev_26557, _G_L_26562, __active_26596_alt_26620, __active_26596_in_dense_26623, _G_H_26565, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _D_reached_26584, finch_size(_active_26596, 0), finch_size(_active_26596, 1), finch_size(_G_L_26562, 1))
                                _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                            else
                                __active_26596_use_dense_26624 = glam_release!(__active_26596_use_dense_26624, glam_args)
                                _D_reached_26584 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_26596_alt_26620, 0), finch_size(_G_L_26562, 1), ))
                                (__active_26596_alt_26620, __active_26596_in_dense_26623, _D_bucket_prev_26557, _D_reached_26584, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_12bb0c240e5b48c3a048bce1bf348c9e(__active_26596_alt_26620, _D_bucket_26556, _D_bucket_prev_26557, _G_L_26562, __active_26596_in_dense_26623, _G_H_26565, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _D_reached_26584, finch_size(__active_26596_alt_26620, 0), finch_size(__active_26596_alt_26620, 1), finch_size(_G_L_26562, 1))
                                _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                            end
                            _D_bucket_26556 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _count_26581 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_26590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_26596_alt_26620, __active_26596_in_dense_26623, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_07b451fbc74f4c4c818381ef13bca493(D, _D_reached_26584, _lo_26582, _hi_26583, _D_bucket_prev_26557, __active_26596_alt_26620, __active_26596_in_dense_26623, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _start_26555, _D_bucket_26556, _count_26581, _condition_26590, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_26584, 0), finch_size(_D_reached_26584, 1), finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1))
                            _D_reached_26584 = glam_release!(_D_reached_26584, glam_args)
                            _count_26581 = glam_release!(_count_26581, glam_args)
                        end
                        _condition_26590 = glam_release!(_condition_26590, glam_args)
                        break
                    end
                    _condition_26590 = glam_release!(_condition_26590, glam_args)
                    __active_26596_in_alt_26628 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_26596_in_alt_26628, _G_H_26565, _G_L_26562, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_de752c1fcb6a45b7874b4bf953cee1e2(__active_26596_in_dense_26623, _G_H_26565, _G_L_26562, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_in_alt_26628)
                    __active_26596_alt_26620 = glam_release!(__active_26596_alt_26620, glam_args)
                    __active_26596_in_dense_26623 = glam_release!(__active_26596_in_dense_26623, glam_args)
                    _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                    _D_bucket_prev_26557 = glam_release!(_D_bucket_prev_26557, glam_args)
                    _active_26596 = glam_release!(_active_26596, glam_args)
                    if __active_26596_in_alt_26628[]
                        __active_26596_in_alt_26628 = glam_release!(__active_26596_in_alt_26628, glam_args)
                    else
                        __active_26596_in_alt_26628 = glam_release!(__active_26596_in_alt_26628, glam_args)
                    end
                    break
                end
                _condition_26590 = glam_release!(_condition_26590, glam_args)
                _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                _D_bucket_26556 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_26556_prev_26597 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _init_arg_26607 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_26608 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_26556_prev_26597, _D_bucket_26556, _G_H_26565, _G_L_26562, _bucket_26579, _delta_26554, _init_arg_26607, _init_arg_26608, _start_26555, D, ) = kernel_8f7c7cd0bef14e6eabd8c8ec3923e414(D, _lo_26582, _hi_26583, _G_H_26565, _G_L_26562, _bucket_26579, _delta_26554, _start_26555, _D_bucket_26556, __D_bucket_26556_prev_26597, _init_arg_26607, _init_arg_26608, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1))
                _hi_26583 = glam_release!(_hi_26583, glam_args)
                _lo_26582 = glam_release!(_lo_26582, glam_args)
                _active_26598 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_26607[]) * Int(_init_arg_26608[]))), Int(_init_arg_26608[])), Int(_init_arg_26607[])))
                _init_arg_26607 = glam_release!(_init_arg_26607, glam_args)
                _init_arg_26608 = glam_release!(_init_arg_26608, glam_args)
                _D_reached_heavy_26587 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_26556, 0), finch_size(_G_H_26565, 1), ))
                _remaining_26580 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_26591 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _init_arg_26603 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_26604 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_26556_prev_26597, _G_H_26565, _G_L_26562, _active_26598, _bucket_26579, _condition_26591, _delta_26554, _init_arg_26603, _init_arg_26604, _start_26555, D, ) = kernel_7a2b83371eb947f49cd1ed89202d934e(_D_bucket_26556, _G_H_26565, D, _bucket_26579, _start_26555, _delta_26554, __D_bucket_26556_prev_26597, _G_L_26562, _active_26598, _D_reached_heavy_26587, _remaining_26580, _condition_26591, _init_arg_26603, _init_arg_26604, finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), finch_size(_G_H_26565, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_26587, 0), finch_size(_D_reached_heavy_26587, 1))
                _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                _D_reached_heavy_26587 = glam_release!(_D_reached_heavy_26587, glam_args)
                _remaining_26580 = glam_release!(_remaining_26580, glam_args)
                _active_26596 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_26603[]) * Int(_init_arg_26604[]))), Int(_init_arg_26604[])), Int(_init_arg_26603[])))
                _init_arg_26603 = glam_release!(_init_arg_26603, glam_args)
                _init_arg_26604 = glam_release!(_init_arg_26604, glam_args)
                _init_arg_26639 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _init_arg_26640 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (__D_bucket_26556_prev_26597, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _condition_26591, _delta_26554, _init_arg_26639, _init_arg_26640, _start_26555, D, ) = kernel_1f6bf910cafe4251bb8aa03c3c82cf2c(_active_26598, __D_bucket_26556_prev_26597, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _condition_26591, _delta_26554, _start_26555, D, _init_arg_26639, _init_arg_26640)
                _active_26598 = glam_release!(_active_26598, glam_args)
                __active_26598_alt_26638 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_26639[]) * Int(_init_arg_26640[]))), Int(_init_arg_26640[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_26639[]) + 1)), zeros(Bool, Int(_init_arg_26639[]) * Int(_init_arg_26640[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_26639[])))
                _init_arg_26639 = glam_release!(_init_arg_26639, glam_args)
                _init_arg_26640 = glam_release!(_init_arg_26640, glam_args)
                __active_26598_in_dense_26641 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _condition_26591, _delta_26554, _start_26555, D, ) = kernel_5a9fb5f7a4fb4a6180dcb7eb987bfbea(__D_bucket_26556_prev_26597, __active_26598_alt_26638, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _condition_26591, _delta_26554, _start_26555, D, __active_26598_in_dense_26641)
                while _condition_26591[]
                    _condition_26591 = glam_release!(_condition_26591, glam_args)
                    _lo_26582 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_26583 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_bucket_26556 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_26581 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_26590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_1f2b6067c7c4438480033335ef0966e0(_start_26555, _bucket_26579, _delta_26554, D, __D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _lo_26582, _hi_26583, _D_bucket_26556, _count_26581, _condition_26590, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1))
                    _count_26581 = glam_release!(_count_26581, glam_args)
                    while _condition_26590[]
                        _condition_26590 = glam_release!(_condition_26590, glam_args)
                        _D_bucket_prev_26557 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), ))
                        _D_reached_26584 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), ))
                        _count_26581 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_26590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _init_arg_26630 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _init_arg_26631 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _D_bucket_prev_26557, _D_bucket_26556 = _D_bucket_26556, _D_bucket_prev_26557
                        (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _init_arg_26630, _init_arg_26631, _lo_26582, _start_26555, D, ) = kernel_fb3217521b014baf8cda67f8fc741df7(_D_bucket_26556, _G_L_26562, D, _lo_26582, _hi_26583, _active_26596, __D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _bucket_26579, _delta_26554, _start_26555, _D_bucket_prev_26557, _D_reached_26584, _count_26581, _condition_26590, _init_arg_26630, _init_arg_26631, finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), finch_size(_G_L_26562, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), finch_size(_D_reached_26584, 0), finch_size(_D_reached_26584, 1))
                        _D_reached_26584 = glam_release!(_D_reached_26584, glam_args)
                        _count_26581 = glam_release!(_count_26581, glam_args)
                        __active_26596_alt_26629 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_26630[]) * Int(_init_arg_26631[]))), Int(_init_arg_26631[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_26630[]) + 1)), zeros(Bool, Int(_init_arg_26630[]) * Int(_init_arg_26631[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_26630[])))
                        _init_arg_26630 = glam_release!(_init_arg_26630, glam_args)
                        _init_arg_26631 = glam_release!(_init_arg_26631, glam_args)
                        __active_26596_in_dense_26632 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_d8c719ae579546688f709cad9d04026f(__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_in_dense_26632)
                        while _condition_26590[]
                            _condition_26590 = glam_release!(_condition_26590, glam_args)
                            _active_26596 = glam_release!(_active_26596, glam_args)
                            _active_26596 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                            _D_reached_26584 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                            _count_26581 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_26590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_cec42daeecb54409840ee5999f64a9d7(_D_bucket_prev_26557, _D_bucket_26556, _G_L_26562, D, _lo_26582, _hi_26583, __D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _bucket_26579, _delta_26554, _start_26555, _active_26596, _D_reached_26584, _count_26581, _condition_26590, finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), finch_size(_G_L_26562, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_26596, 0), finch_size(_active_26596, 1), finch_size(_D_reached_26584, 0), finch_size(_D_reached_26584, 1))
                            _D_reached_26584 = glam_release!(_D_reached_26584, glam_args)
                            _count_26581 = glam_release!(_count_26581, glam_args)
                            while _condition_26590[]
                                _condition_26590 = glam_release!(_condition_26590, glam_args)
                                if __active_26596_in_dense_26632[]
                                    __active_26596_in_dense_26632 = glam_release!(__active_26596_in_dense_26632, glam_args)
                                    _active_26596 = glam_release!(_active_26596, glam_args)
                                    _active_26596 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                                    __active_26596_nnz_26635 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    __active_26596_use_dense_26633 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __active_26596_to_sparse_26634 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_to_sparse_26634, __active_26596_use_dense_26633, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_b27079617be249adb2c0902ae5e11c38(_D_bucket_prev_26557, _D_bucket_26556, __D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _active_26596, __active_26596_nnz_26635, __active_26596_use_dense_26633, __active_26596_to_sparse_26634, finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), finch_size(_active_26596, 0), finch_size(_active_26596, 1))
                                    __active_26596_nnz_26635 = glam_release!(__active_26596_nnz_26635, glam_args)
                                    if __active_26596_to_sparse_26634[]
                                        __active_26596_to_sparse_26634 = glam_release!(__active_26596_to_sparse_26634, glam_args)
                                        __active_26596_alt_26629 = glam_release!(__active_26596_alt_26629, glam_args)
                                        __active_26596_alt_26629 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_26596, 0), finch_size(_active_26596, 1), ))
                                        (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_use_dense_26633, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_7468004da16949ec884e0609e9f2d151(_active_26596, __D_bucket_26556_prev_26597, __active_26596_use_dense_26633, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_alt_26629, finch_size(_active_26596, 0), finch_size(_active_26596, 1))
                                    else
                                        __active_26596_to_sparse_26634 = glam_release!(__active_26596_to_sparse_26634, glam_args)
                                    end
                                else
                                    __active_26596_in_dense_26632 = glam_release!(__active_26596_in_dense_26632, glam_args)
                                    __active_26596_alt_26629 = glam_release!(__active_26596_alt_26629, glam_args)
                                    __active_26596_alt_26629 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                                    (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_a95ea6da54b74787bc32dc353991be92(_D_bucket_prev_26557, _D_bucket_26556, __D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_alt_26629, finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1))
                                    __active_26596_stored_26636 = glam_dimension_size(__active_26596_alt_26629, 1)
                                    __active_26596_use_dense_26633 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_use_dense_26633, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_7d169187fbf74749a84f2f8afa72cad6(__active_26596_stored_26636, __active_26596_alt_26629, __D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_use_dense_26633)
                                    __active_26596_stored_26636 = glam_release!(__active_26596_stored_26636, glam_args)
                                    if __active_26596_use_dense_26633[]
                                        _active_26596 = glam_release!(_active_26596, glam_args)
                                        _active_26596 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_26596_alt_26629, 0), finch_size(__active_26596_alt_26629, 1), ))
                                        (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_use_dense_26633, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_3303d0c6e84a4cdcb125842adbe7bdbf(__active_26596_alt_26629, __D_bucket_26556_prev_26597, __active_26596_use_dense_26633, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _active_26596, finch_size(__active_26596_alt_26629, 0), finch_size(__active_26596_alt_26629, 1))
                                    end
                                end
                                __active_26596_in_dense_26632 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26596_use_dense_26633, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_793d8fc89942498eb20a00cae947daa3(__active_26596_use_dense_26633, __D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_in_dense_26632)
                                if __active_26596_use_dense_26633[]
                                    __active_26596_use_dense_26633 = glam_release!(__active_26596_use_dense_26633, glam_args)
                                    _D_reached_26584 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_26596, 0), finch_size(_G_L_26562, 1), ))
                                    (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_prev_26557, _D_reached_26584, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_ec5fe77c0fba421798cfaf994cf50d55(_active_26596, _D_bucket_26556, _D_bucket_prev_26557, _G_L_26562, __D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _D_reached_26584, finch_size(_active_26596, 0), finch_size(_active_26596, 1), finch_size(_G_L_26562, 1))
                                    _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                                else
                                    __active_26596_use_dense_26633 = glam_release!(__active_26596_use_dense_26633, glam_args)
                                    _D_reached_26584 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_26596_alt_26629, 0), finch_size(_G_L_26562, 1), ))
                                    (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_prev_26557, _D_reached_26584, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_6eca3b8df0a34084a59ebcc00ae392a6(__active_26596_alt_26629, _D_bucket_26556, _D_bucket_prev_26557, _G_L_26562, __D_bucket_26556_prev_26597, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _D_reached_26584, finch_size(__active_26596_alt_26629, 0), finch_size(__active_26596_alt_26629, 1), finch_size(_G_L_26562, 1))
                                    _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                                end
                                _D_bucket_26556 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                _count_26581 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_26590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_ff759e156c7349feba65dbdd3279e0c4(D, _D_reached_26584, _lo_26582, _hi_26583, _D_bucket_prev_26557, __D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _start_26555, _D_bucket_26556, _count_26581, _condition_26590, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_26584, 0), finch_size(_D_reached_26584, 1), finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1))
                                _D_reached_26584 = glam_release!(_D_reached_26584, glam_args)
                                _count_26581 = glam_release!(_count_26581, glam_args)
                            end
                            _condition_26590 = glam_release!(_condition_26590, glam_args)
                            break
                        end
                        _condition_26590 = glam_release!(_condition_26590, glam_args)
                        __active_26596_in_alt_26637 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_alt_26637, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_df6692542c2644a78d92a629770cf498(__active_26596_in_dense_26632, __D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_in_alt_26637)
                        __active_26596_in_dense_26632 = glam_release!(__active_26596_in_dense_26632, glam_args)
                        _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                        _D_bucket_prev_26557 = glam_release!(_D_bucket_prev_26557, glam_args)
                        if __active_26596_in_alt_26637[]
                            __active_26596_in_alt_26637 = glam_release!(__active_26596_in_alt_26637, glam_args)
                            _active_26596 = glam_release!(_active_26596, glam_args)
                            _active_26596 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_26596_alt_26629, 0), finch_size(__active_26596_alt_26629, 1), ))
                            (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_66715c3bbd3547719d535887c0aa9a88(__active_26596_alt_26629, __D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _active_26596, finch_size(__active_26596_alt_26629, 0), finch_size(__active_26596_alt_26629, 1))
                            __active_26596_alt_26629 = glam_release!(__active_26596_alt_26629, glam_args)
                        else
                            __active_26596_in_alt_26637 = glam_release!(__active_26596_in_alt_26637, glam_args)
                            __active_26596_alt_26629 = glam_release!(__active_26596_alt_26629, glam_args)
                        end
                        break
                    end
                    _condition_26590 = glam_release!(_condition_26590, glam_args)
                    _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                    _D_bucket_26556 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_26598 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_heavy_26587 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _remaining_26580 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_26591 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _condition_26591, _delta_26554, _start_26555, D, ) = kernel_c638fd0b736f46c8a79736ddd5439cc8(D, _lo_26582, _hi_26583, __D_bucket_26556_prev_26597, _G_H_26565, _bucket_26579, _start_26555, _delta_26554, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_L_26562, _active_26596, _D_bucket_26556, _active_26598, _D_reached_heavy_26587, _remaining_26580, _condition_26591, finch_size(D, 0), finch_size(D, 1), finch_size(__D_bucket_26556_prev_26597, 0), finch_size(__D_bucket_26556_prev_26597, 1), finch_size(_G_H_26565, 1), finch_size(_active_26598, 0), finch_size(_active_26598, 1), finch_size(_D_reached_heavy_26587, 0), finch_size(_D_reached_heavy_26587, 1))
                    _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                    _D_reached_heavy_26587 = glam_release!(_D_reached_heavy_26587, glam_args)
                    _hi_26583 = glam_release!(_hi_26583, glam_args)
                    _lo_26582 = glam_release!(_lo_26582, glam_args)
                    _remaining_26580 = glam_release!(_remaining_26580, glam_args)
                    while _condition_26591[]
                        _condition_26591 = glam_release!(_condition_26591, glam_args)
                        _lo_26582 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _hi_26583 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _D_bucket_26556 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _count_26581 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_26590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_dc2d8aa5c5af422087e01f26b7f2610a(_start_26555, _bucket_26579, _delta_26554, D, __D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _lo_26582, _hi_26583, _D_bucket_26556, _count_26581, _condition_26590, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1))
                        _count_26581 = glam_release!(_count_26581, glam_args)
                        while _condition_26590[]
                            _condition_26590 = glam_release!(_condition_26590, glam_args)
                            _D_bucket_prev_26557 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), ))
                            _D_reached_26584 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), ))
                            _count_26581 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _condition_26590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            _init_arg_26630 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _init_arg_26631 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            _D_bucket_prev_26557, _D_bucket_26556 = _D_bucket_26556, _D_bucket_prev_26557
                            (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _init_arg_26630, _init_arg_26631, _lo_26582, _start_26555, D, ) = kernel_47f3ce5d98174a0d9a85865af5fc1b9e(_D_bucket_26556, _G_L_26562, D, _lo_26582, _hi_26583, _active_26596, __D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _active_26598, _bucket_26579, _delta_26554, _start_26555, _D_bucket_prev_26557, _D_reached_26584, _count_26581, _condition_26590, _init_arg_26630, _init_arg_26631, finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), finch_size(_G_L_26562, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), finch_size(_D_reached_26584, 0), finch_size(_D_reached_26584, 1))
                            _D_reached_26584 = glam_release!(_D_reached_26584, glam_args)
                            _count_26581 = glam_release!(_count_26581, glam_args)
                            __active_26596_alt_26629 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_26630[]) * Int(_init_arg_26631[]))), Int(_init_arg_26631[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_26630[]) + 1)), zeros(Bool, Int(_init_arg_26630[]) * Int(_init_arg_26631[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_26630[])))
                            _init_arg_26630 = glam_release!(_init_arg_26630, glam_args)
                            _init_arg_26631 = glam_release!(_init_arg_26631, glam_args)
                            __active_26596_in_dense_26632 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_aa4cdbcb59564782a98a4dab1b6dbd9f(__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_in_dense_26632)
                            while _condition_26590[]
                                _condition_26590 = glam_release!(_condition_26590, glam_args)
                                _active_26596 = glam_release!(_active_26596, glam_args)
                                _active_26596 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                                _D_reached_26584 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                                _count_26581 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                _condition_26590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_4a2fc258639f4c6aa50560a076518119(_D_bucket_prev_26557, _D_bucket_26556, _G_L_26562, D, _lo_26582, _hi_26583, __D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _active_26598, _bucket_26579, _delta_26554, _start_26555, _active_26596, _D_reached_26584, _count_26581, _condition_26590, finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1), finch_size(_G_L_26562, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_active_26596, 0), finch_size(_active_26596, 1), finch_size(_D_reached_26584, 0), finch_size(_D_reached_26584, 1))
                                _D_reached_26584 = glam_release!(_D_reached_26584, glam_args)
                                _count_26581 = glam_release!(_count_26581, glam_args)
                                while _condition_26590[]
                                    _condition_26590 = glam_release!(_condition_26590, glam_args)
                                    if __active_26596_in_dense_26632[]
                                        __active_26596_in_dense_26632 = glam_release!(__active_26596_in_dense_26632, glam_args)
                                        _active_26596 = glam_release!(_active_26596, glam_args)
                                        _active_26596 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                                        __active_26596_nnz_26635 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                        __active_26596_use_dense_26633 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        __active_26596_to_sparse_26634 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_to_sparse_26634, __active_26596_use_dense_26633, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_d5f1c3ece2514331a86828d37531d62b(_D_bucket_prev_26557, _D_bucket_26556, __D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _active_26596, __active_26596_nnz_26635, __active_26596_use_dense_26633, __active_26596_to_sparse_26634, finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), finch_size(_active_26596, 0), finch_size(_active_26596, 1))
                                        __active_26596_nnz_26635 = glam_release!(__active_26596_nnz_26635, glam_args)
                                        if __active_26596_to_sparse_26634[]
                                            __active_26596_to_sparse_26634 = glam_release!(__active_26596_to_sparse_26634, glam_args)
                                            __active_26596_alt_26629 = glam_release!(__active_26596_alt_26629, glam_args)
                                            __active_26596_alt_26629 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_26596, 0), finch_size(_active_26596, 1), ))
                                            (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_use_dense_26633, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_dd7b93c78103488e9a391cfa215615bf(_active_26596, __D_bucket_26556_prev_26597, __active_26596_use_dense_26633, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_alt_26629, finch_size(_active_26596, 0), finch_size(_active_26596, 1))
                                        else
                                            __active_26596_to_sparse_26634 = glam_release!(__active_26596_to_sparse_26634, glam_args)
                                        end
                                    else
                                        __active_26596_in_dense_26632 = glam_release!(__active_26596_in_dense_26632, glam_args)
                                        __active_26596_alt_26629 = glam_release!(__active_26596_alt_26629, glam_args)
                                        __active_26596_alt_26629 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1), ))
                                        (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_18d8d16054174d4d857c979f618f8a4e(_D_bucket_prev_26557, _D_bucket_26556, __D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_alt_26629, finch_size(_D_bucket_prev_26557, 0), finch_size(_D_bucket_prev_26557, 1))
                                        __active_26596_stored_26636 = glam_dimension_size(__active_26596_alt_26629, 1)
                                        __active_26596_use_dense_26633 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                        (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_use_dense_26633, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_418d6bd7a9a7439fa7480b8aa416c555(__active_26596_stored_26636, __active_26596_alt_26629, __D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_use_dense_26633)
                                        __active_26596_stored_26636 = glam_release!(__active_26596_stored_26636, glam_args)
                                        if __active_26596_use_dense_26633[]
                                            _active_26596 = glam_release!(_active_26596, glam_args)
                                            _active_26596 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_26596_alt_26629, 0), finch_size(__active_26596_alt_26629, 1), ))
                                            (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_use_dense_26633, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_72bd01163e6241b690d0a1e3bbd567ea(__active_26596_alt_26629, __D_bucket_26556_prev_26597, __active_26596_use_dense_26633, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _active_26596, finch_size(__active_26596_alt_26629, 0), finch_size(__active_26596_alt_26629, 1))
                                        end
                                    end
                                    __active_26596_in_dense_26632 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26596_use_dense_26633, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_143ecea27c8b478faf31a9d27f48e138(__active_26596_use_dense_26633, __D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_in_dense_26632)
                                    if __active_26596_use_dense_26633[]
                                        __active_26596_use_dense_26633 = glam_release!(__active_26596_use_dense_26633, glam_args)
                                        _D_reached_26584 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_26596, 0), finch_size(_G_L_26562, 1), ))
                                        (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_prev_26557, _D_reached_26584, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_c2ee3b6f13fc4f57ba4a7777c25c5981(_active_26596, _D_bucket_26556, _D_bucket_prev_26557, _G_L_26562, __D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _D_reached_26584, finch_size(_active_26596, 0), finch_size(_active_26596, 1), finch_size(_G_L_26562, 1))
                                        _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                                    else
                                        __active_26596_use_dense_26633 = glam_release!(__active_26596_use_dense_26633, glam_args)
                                        _D_reached_26584 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_26596_alt_26629, 0), finch_size(_G_L_26562, 1), ))
                                        (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_prev_26557, _D_reached_26584, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_269aa48245b04f40a7f6b5ef11e76da5(__active_26596_alt_26629, _D_bucket_26556, _D_bucket_prev_26557, _G_L_26562, __D_bucket_26556_prev_26597, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _D_reached_26584, finch_size(__active_26596_alt_26629, 0), finch_size(__active_26596_alt_26629, 1), finch_size(_G_L_26562, 1))
                                        _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                                    end
                                    _D_bucket_26556 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                                    _count_26581 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    _condition_26590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _D_bucket_prev_26557, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _condition_26590, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_edbd84a01dd14c2a91f7eaa97a626516(D, _D_reached_26584, _lo_26582, _hi_26583, _D_bucket_prev_26557, __D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_dense_26632, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, _D_bucket_26556, _count_26581, _condition_26590, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_26584, 0), finch_size(_D_reached_26584, 1), finch_size(_D_bucket_26556, 0), finch_size(_D_bucket_26556, 1))
                                    _D_reached_26584 = glam_release!(_D_reached_26584, glam_args)
                                    _count_26581 = glam_release!(_count_26581, glam_args)
                                end
                                _condition_26590 = glam_release!(_condition_26590, glam_args)
                                break
                            end
                            _condition_26590 = glam_release!(_condition_26590, glam_args)
                            __active_26596_in_alt_26637 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26596_in_alt_26637, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_72a702fe085f4330abddfd7cf7ee0cb1(__active_26596_in_dense_26632, __D_bucket_26556_prev_26597, __active_26596_alt_26629, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, __active_26596_in_alt_26637)
                            __active_26596_in_dense_26632 = glam_release!(__active_26596_in_dense_26632, glam_args)
                            _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                            _D_bucket_prev_26557 = glam_release!(_D_bucket_prev_26557, glam_args)
                            if __active_26596_in_alt_26637[]
                                __active_26596_in_alt_26637 = glam_release!(__active_26596_in_alt_26637, glam_args)
                                _active_26596 = glam_release!(_active_26596, glam_args)
                                _active_26596 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_26596_alt_26629, 0), finch_size(__active_26596_alt_26629, 1), ))
                                (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, ) = kernel_dfcfe6be66a14cf38dd8071c92e13dc5(__active_26596_alt_26629, __D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26598, _bucket_26579, _delta_26554, _hi_26583, _lo_26582, _start_26555, D, _active_26596, finch_size(__active_26596_alt_26629, 0), finch_size(__active_26596_alt_26629, 1))
                                __active_26596_alt_26629 = glam_release!(__active_26596_alt_26629, glam_args)
                            else
                                __active_26596_in_alt_26637 = glam_release!(__active_26596_in_alt_26637, glam_args)
                                __active_26596_alt_26629 = glam_release!(__active_26596_alt_26629, glam_args)
                            end
                            break
                        end
                        _condition_26590 = glam_release!(_condition_26590, glam_args)
                        _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                        _D_bucket_26556 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, D, ) = kernel_778c6231e55f48dbb446de257dd3b0e2(D, _lo_26582, _hi_26583, __D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, _D_bucket_26556, finch_size(D, 0), finch_size(D, 1))
                        _hi_26583 = glam_release!(_hi_26583, glam_args)
                        _lo_26582 = glam_release!(_lo_26582, glam_args)
                        if __active_26598_in_dense_26641[]
                            __active_26598_in_dense_26641 = glam_release!(__active_26598_in_dense_26641, glam_args)
                            _active_26598 = glam_release!(_active_26598, glam_args)
                            _active_26598 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_26556_prev_26597, 0), finch_size(__D_bucket_26556_prev_26597, 1), ))
                            __active_26598_nnz_26644 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __active_26598_use_dense_26642 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_26598_to_sparse_26643 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_to_sparse_26643, __active_26598_use_dense_26642, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, D, ) = kernel_e81d3dcb267145c6a912f38f1764c4e8(__D_bucket_26556_prev_26597, _D_bucket_26556, __active_26598_alt_26638, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _start_26555, D, _active_26598, __active_26598_nnz_26644, __active_26598_use_dense_26642, __active_26598_to_sparse_26643, finch_size(__D_bucket_26556_prev_26597, 0), finch_size(__D_bucket_26556_prev_26597, 1), finch_size(_active_26598, 0), finch_size(_active_26598, 1))
                            __active_26598_nnz_26644 = glam_release!(__active_26598_nnz_26644, glam_args)
                            if __active_26598_to_sparse_26643[]
                                __active_26598_to_sparse_26643 = glam_release!(__active_26598_to_sparse_26643, glam_args)
                                __active_26598_alt_26638 = glam_release!(__active_26598_alt_26638, glam_args)
                                __active_26598_alt_26638 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_26598, 0), finch_size(_active_26598, 1), ))
                                (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_use_dense_26642, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, D, ) = kernel_21f6f5ab7b58475db5f9c40810956733(_active_26598, __D_bucket_26556_prev_26597, __active_26598_use_dense_26642, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _start_26555, D, __active_26598_alt_26638, finch_size(_active_26598, 0), finch_size(_active_26598, 1))
                            else
                                __active_26598_to_sparse_26643 = glam_release!(__active_26598_to_sparse_26643, glam_args)
                            end
                        else
                            __active_26598_in_dense_26641 = glam_release!(__active_26598_in_dense_26641, glam_args)
                            __active_26598_alt_26638 = glam_release!(__active_26598_alt_26638, glam_args)
                            __active_26598_alt_26638 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_26556_prev_26597, 0), finch_size(__D_bucket_26556_prev_26597, 1), ))
                            (__D_bucket_26556_prev_26597, __active_26598_alt_26638, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, D, ) = kernel_ff64dadefe714384ac7beb397a3e8fe9(__D_bucket_26556_prev_26597, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, D, __active_26598_alt_26638, finch_size(__D_bucket_26556_prev_26597, 0), finch_size(__D_bucket_26556_prev_26597, 1))
                            __active_26598_stored_26645 = glam_dimension_size(__active_26598_alt_26638, 1)
                            __active_26598_use_dense_26642 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_use_dense_26642, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, D, ) = kernel_34d8d9a8c4fd4a868100ed304a1192a4(__active_26598_stored_26645, __active_26598_alt_26638, __D_bucket_26556_prev_26597, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, D, __active_26598_use_dense_26642)
                            __active_26598_stored_26645 = glam_release!(__active_26598_stored_26645, glam_args)
                            if __active_26598_use_dense_26642[]
                                _active_26598 = glam_release!(_active_26598, glam_args)
                                _active_26598 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_26598_alt_26638, 0), finch_size(__active_26598_alt_26638, 1), ))
                                (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_use_dense_26642, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, D, ) = kernel_ab8106dc69974a2fb58a3c1bf7e26f81(__active_26598_alt_26638, __D_bucket_26556_prev_26597, __active_26598_use_dense_26642, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _start_26555, D, _active_26598, finch_size(__active_26598_alt_26638, 0), finch_size(__active_26598_alt_26638, 1))
                            end
                        end
                        __active_26598_in_dense_26641 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, __active_26598_use_dense_26642, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, D, ) = kernel_9cf858910dcd40599a1078dfa699d11e(__active_26598_use_dense_26642, __D_bucket_26556_prev_26597, __active_26598_alt_26638, _D_bucket_26556, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, D, __active_26598_in_dense_26641)
                        if __active_26598_use_dense_26642[]
                            __active_26598_use_dense_26642 = glam_release!(__active_26598_use_dense_26642, glam_args)
                            _D_reached_heavy_26587 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_26598, 0), finch_size(_G_H_26565, 1), ))
                            (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_reached_heavy_26587, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, D, ) = kernel_d150429d548845069ade7baf43988f5d(_active_26598, _D_bucket_26556, __D_bucket_26556_prev_26597, _G_H_26565, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_L_26562, _active_26596, _bucket_26579, _delta_26554, _start_26555, D, _D_reached_heavy_26587, finch_size(_active_26598, 0), finch_size(_active_26598, 1), finch_size(_G_H_26565, 1))
                            _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                        else
                            __active_26598_use_dense_26642 = glam_release!(__active_26598_use_dense_26642, glam_args)
                            _D_reached_heavy_26587 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_26598_alt_26638, 0), finch_size(_G_H_26565, 1), ))
                            (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _D_reached_heavy_26587, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, D, ) = kernel_7f73ab85b55e46a9a270fe0a950eaeed(__active_26598_alt_26638, _D_bucket_26556, __D_bucket_26556_prev_26597, _G_H_26565, __active_26598_in_dense_26641, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _delta_26554, _start_26555, D, _D_reached_heavy_26587, finch_size(__active_26598_alt_26638, 0), finch_size(__active_26598_alt_26638, 1), finch_size(_G_H_26565, 1))
                            _D_bucket_26556 = glam_release!(_D_bucket_26556, glam_args)
                        end
                        _remaining_26580 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        _condition_26591 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _bucket_26579, _condition_26591, _delta_26554, _start_26555, D, ) = kernel_0bc324a0ddaa41b2ba117559603210f2(D, _D_reached_heavy_26587, _bucket_26579, _start_26555, _delta_26554, __D_bucket_26556_prev_26597, __active_26598_alt_26638, __active_26598_in_dense_26641, _G_H_26565, _G_L_26562, _active_26596, _active_26598, _remaining_26580, _condition_26591, finch_size(D, 0), finch_size(D, 1), finch_size(_D_reached_heavy_26587, 0), finch_size(_D_reached_heavy_26587, 1))
                        _D_reached_heavy_26587 = glam_release!(_D_reached_heavy_26587, glam_args)
                        _remaining_26580 = glam_release!(_remaining_26580, glam_args)
                    end
                    _condition_26591 = glam_release!(_condition_26591, glam_args)
                    break
                end
                _condition_26591 = glam_release!(_condition_26591, glam_args)
                __active_26598_in_alt_26646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_26598_in_alt_26646, D, ) = kernel_51ebdf984f7d433d8683630f2425588a(__active_26598_in_dense_26641, D, __active_26598_in_alt_26646)
                __D_bucket_26556_prev_26597 = glam_release!(__D_bucket_26556_prev_26597, glam_args)
                __active_26598_alt_26638 = glam_release!(__active_26598_alt_26638, glam_args)
                __active_26598_in_dense_26641 = glam_release!(__active_26598_in_dense_26641, glam_args)
                _G_H_26565 = glam_release!(_G_H_26565, glam_args)
                _G_L_26562 = glam_release!(_G_L_26562, glam_args)
                _active_26596 = glam_release!(_active_26596, glam_args)
                _active_26598 = glam_release!(_active_26598, glam_args)
                _bucket_26579 = glam_release!(_bucket_26579, glam_args)
                _delta_26554 = glam_release!(_delta_26554, glam_args)
                _start_26555 = glam_release!(_start_26555, glam_args)
                if __active_26598_in_alt_26646[]
                    __active_26598_in_alt_26646 = glam_release!(__active_26598_in_alt_26646, glam_args)
                else
                    __active_26598_in_alt_26646 = glam_release!(__active_26598_in_alt_26646, glam_args)
                end
                break
            end
            _condition_26591 = glam_release!(_condition_26591, glam_args)
            _G_H_26565 = glam_release!(_G_H_26565, glam_args)
            _G_L_26562 = glam_release!(_G_L_26562, glam_args)
            _bucket_26579 = glam_release!(_bucket_26579, glam_args)
            _delta_26554 = glam_release!(_delta_26554, glam_args)
            _start_26555 = glam_release!(_start_26555, glam_args)
        end
    else
        _condition_26594 = glam_release!(_condition_26594, glam_args)
        _changed_26674 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_26674, D, G, ) = kernel_2e0f94b318964c5db05a2722439d82a6(D, G, _changed_26674)
        while _changed_26674[]
            _changed_26674 = glam_release!(_changed_26674, glam_args)
            _D_prev_26599 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_26609 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_26610 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_D_prev_26599, _init_arg_26609, _init_arg_26610, D, G, ) = kernel_a037e3e1c89142cab7da1717b64288a4(D, G, _D_prev_26599, _init_arg_26609, _init_arg_26610, finch_size(D, 0), finch_size(D, 1))
            _active_26600 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_26609[]) * Int(_init_arg_26610[]))), Int(_init_arg_26610[])), Int(_init_arg_26609[])))
            _init_arg_26609 = glam_release!(_init_arg_26609, glam_args)
            _init_arg_26610 = glam_release!(_init_arg_26610, glam_args)
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _init_arg_26648 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _init_arg_26649 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            (_D_prev_26599, _init_arg_26648, _init_arg_26649, D, G, ) = kernel_8ef59bd34f904dccb55527892bc69795(D, G, _active_26600, _D_prev_26599, D_new, _init_arg_26648, _init_arg_26649, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _active_26600 = glam_release!(_active_26600, glam_args)
            D_new = glam_release!(D_new, glam_args)
            __active_26600_alt_26647 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_26648[]) * Int(_init_arg_26649[]))), Int(_init_arg_26649[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_26648[]) + 1)), zeros(Bool, Int(_init_arg_26648[]) * Int(_init_arg_26649[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_26648[])))
            _init_arg_26648 = glam_release!(_init_arg_26648, glam_args)
            _init_arg_26649 = glam_release!(_init_arg_26649, glam_args)
            __active_26600_in_dense_26650 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_26665 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_26600_alt_26647, __active_26600_in_dense_26650, _D_prev_26599, _changed_26665, D, G, ) = kernel_db2ef5105bb44823a93caa1f1360c837(__active_26600_alt_26647, _D_prev_26599, D, G, __active_26600_in_dense_26650, _changed_26665)
            while _changed_26665[]
                _changed_26665 = glam_release!(_changed_26665, glam_args)
                _active_26600 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_26599, 0), finch_size(_D_prev_26599, 1), ))
                D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_26599, 0), finch_size(_D_prev_26599, 1), ))
                _changed_26656 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_26600_alt_26647, __active_26600_in_dense_26650, _D_prev_26599, _active_26600, _changed_26656, D, G, ) = kernel_d09f25c22dfa474e8e18751a48bdf4c1(_D_prev_26599, D, G, __active_26600_alt_26647, __active_26600_in_dense_26650, _active_26600, D_new, _changed_26656, finch_size(_D_prev_26599, 0), finch_size(_D_prev_26599, 1), finch_size(G, 1), finch_size(_active_26600, 0), finch_size(_active_26600, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                D_new = glam_release!(D_new, glam_args)
                while _changed_26656[]
                    _changed_26656 = glam_release!(_changed_26656, glam_args)
                    __D_prev_26599_prev_26657 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_26599, 0), finch_size(_D_prev_26599, 1), ))
                    (__D_prev_26599_prev_26657, __active_26600_alt_26647, __active_26600_in_dense_26650, _D_prev_26599, _active_26600, D, G, ) = kernel_b0619eaab1aa414e86e8e92f4d0edaba(_D_prev_26599, __active_26600_alt_26647, __active_26600_in_dense_26650, _active_26600, D, G, __D_prev_26599_prev_26657, finch_size(_D_prev_26599, 0), finch_size(_D_prev_26599, 1))
                    if __active_26600_in_dense_26650[]
                        __active_26600_in_dense_26650 = glam_release!(__active_26600_in_dense_26650, glam_args)
                        _active_26600 = glam_release!(_active_26600, glam_args)
                        _active_26600 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_26599, 0), finch_size(_D_prev_26599, 1), ))
                        __active_26600_nnz_26653 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __active_26600_use_dense_26651 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_26600_to_sparse_26652 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_26599_prev_26657, __active_26600_alt_26647, __active_26600_to_sparse_26652, __active_26600_use_dense_26651, _D_prev_26599, _active_26600, D, G, ) = kernel_0fa16b7bce10424c9312612b018c8f70(_D_prev_26599, D, __D_prev_26599_prev_26657, __active_26600_alt_26647, G, _active_26600, __active_26600_nnz_26653, __active_26600_use_dense_26651, __active_26600_to_sparse_26652, finch_size(_D_prev_26599, 0), finch_size(_D_prev_26599, 1), finch_size(_active_26600, 0), finch_size(_active_26600, 1))
                        __active_26600_nnz_26653 = glam_release!(__active_26600_nnz_26653, glam_args)
                        if __active_26600_to_sparse_26652[]
                            __active_26600_to_sparse_26652 = glam_release!(__active_26600_to_sparse_26652, glam_args)
                            __active_26600_alt_26647 = glam_release!(__active_26600_alt_26647, glam_args)
                            __active_26600_alt_26647 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_26600, 0), finch_size(_active_26600, 1), ))
                            (__D_prev_26599_prev_26657, __active_26600_alt_26647, __active_26600_use_dense_26651, _D_prev_26599, _active_26600, D, G, ) = kernel_5fc8bcb360e74b58a6cf1e69af4abb4d(_active_26600, __D_prev_26599_prev_26657, __active_26600_use_dense_26651, _D_prev_26599, D, G, __active_26600_alt_26647, finch_size(_active_26600, 0), finch_size(_active_26600, 1))
                        else
                            __active_26600_to_sparse_26652 = glam_release!(__active_26600_to_sparse_26652, glam_args)
                        end
                    else
                        __active_26600_in_dense_26650 = glam_release!(__active_26600_in_dense_26650, glam_args)
                        __active_26600_alt_26647 = glam_release!(__active_26600_alt_26647, glam_args)
                        __active_26600_alt_26647 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_26599, 0), finch_size(_D_prev_26599, 1), ))
                        (__D_prev_26599_prev_26657, __active_26600_alt_26647, _D_prev_26599, _active_26600, D, G, ) = kernel_1bb589e48cd84e3eac1cc9a6afcad60e(_D_prev_26599, D, __D_prev_26599_prev_26657, _active_26600, G, __active_26600_alt_26647, finch_size(_D_prev_26599, 0), finch_size(_D_prev_26599, 1))
                        __active_26600_stored_26654 = glam_dimension_size(__active_26600_alt_26647, 1)
                        __active_26600_use_dense_26651 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_prev_26599_prev_26657, __active_26600_alt_26647, __active_26600_use_dense_26651, _D_prev_26599, _active_26600, D, G, ) = kernel_b6b4f91daa7b479ba4ebcc88676f4cf5(__active_26600_stored_26654, __active_26600_alt_26647, __D_prev_26599_prev_26657, _D_prev_26599, _active_26600, D, G, __active_26600_use_dense_26651)
                        __active_26600_stored_26654 = glam_release!(__active_26600_stored_26654, glam_args)
                        if __active_26600_use_dense_26651[]
                            _active_26600 = glam_release!(_active_26600, glam_args)
                            _active_26600 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_26600_alt_26647, 0), finch_size(__active_26600_alt_26647, 1), ))
                            (__D_prev_26599_prev_26657, __active_26600_alt_26647, __active_26600_use_dense_26651, _D_prev_26599, _active_26600, D, G, ) = kernel_f63e5104a4a74e42a2bc4543e9be4458(__active_26600_alt_26647, __D_prev_26599_prev_26657, __active_26600_use_dense_26651, _D_prev_26599, D, G, _active_26600, finch_size(__active_26600_alt_26647, 0), finch_size(__active_26600_alt_26647, 1))
                        end
                    end
                    __active_26600_in_dense_26650 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_prev_26599_prev_26657, __active_26600_alt_26647, __active_26600_in_dense_26650, __active_26600_use_dense_26651, _D_prev_26599, _active_26600, D, G, ) = kernel_87bcebc549fa4b0ba88f8c85ae1e66e7(__active_26600_use_dense_26651, __D_prev_26599_prev_26657, __active_26600_alt_26647, _D_prev_26599, _active_26600, D, G, __active_26600_in_dense_26650)
                    if __active_26600_use_dense_26651[]
                        __active_26600_use_dense_26651 = glam_release!(__active_26600_use_dense_26651, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_26600, 0), finch_size(G, 1), ))
                        (__D_prev_26599_prev_26657, __active_26600_alt_26647, __active_26600_in_dense_26650, _D_prev_26599, _active_26600, D, D_new, G, ) = kernel_47542391ea3a44a6806b2a459cf80939(_active_26600, D, _D_prev_26599, G, __D_prev_26599_prev_26657, __active_26600_alt_26647, __active_26600_in_dense_26650, D_new, finch_size(_active_26600, 0), finch_size(_active_26600, 1), finch_size(G, 1))
                    else
                        __active_26600_use_dense_26651 = glam_release!(__active_26600_use_dense_26651, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_26600_alt_26647, 0), finch_size(G, 1), ))
                        (__D_prev_26599_prev_26657, __active_26600_alt_26647, __active_26600_in_dense_26650, _D_prev_26599, _active_26600, D, D_new, G, ) = kernel_d0915070eae540afb9f81b6f98a30a8d(__active_26600_alt_26647, D, _D_prev_26599, G, __D_prev_26599_prev_26657, __active_26600_in_dense_26650, _active_26600, D_new, finch_size(__active_26600_alt_26647, 0), finch_size(__active_26600_alt_26647, 1), finch_size(G, 1))
                    end
                    __D_prev_26599_changed_26660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_changed_26664 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_26656 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_26600_alt_26647, __active_26600_in_dense_26650, _D_prev_26599, _active_26600, _changed_26656, D, G, ) = kernel_7ee8b464c35943338e813eac208f5919(D, D_new, _D_prev_26599, __D_prev_26599_prev_26657, __active_26600_alt_26647, __active_26600_in_dense_26650, _active_26600, G, __D_prev_26599_changed_26660, _D_changed_26664, _changed_26656, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_26599, 0), finch_size(_D_prev_26599, 1))
                    __D_prev_26599_changed_26660 = glam_release!(__D_prev_26599_changed_26660, glam_args)
                    __D_prev_26599_prev_26657 = glam_release!(__D_prev_26599_prev_26657, glam_args)
                    _D_changed_26664 = glam_release!(_D_changed_26664, glam_args)
                    D_new = glam_release!(D_new, glam_args)
                end
                _changed_26656 = glam_release!(_changed_26656, glam_args)
                break
            end
            _changed_26665 = glam_release!(_changed_26665, glam_args)
            __active_26600_in_alt_26655 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_26600_in_alt_26655, D, ) = kernel_51ebdf984f7d433d8683630f2425588a(__active_26600_in_dense_26650, D, __active_26600_in_alt_26655)
            __active_26600_alt_26647 = glam_release!(__active_26600_alt_26647, glam_args)
            __active_26600_in_dense_26650 = glam_release!(__active_26600_in_dense_26650, glam_args)
            _D_prev_26599 = glam_release!(_D_prev_26599, glam_args)
            _active_26600 = glam_release!(_active_26600, glam_args)
            if __active_26600_in_alt_26655[]
                __active_26600_in_alt_26655 = glam_release!(__active_26600_in_alt_26655, glam_args)
            else
                __active_26600_in_alt_26655 = glam_release!(__active_26600_in_alt_26655, glam_args)
            end
            break
        end
        _changed_26674 = glam_release!(_changed_26674, glam_args)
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
