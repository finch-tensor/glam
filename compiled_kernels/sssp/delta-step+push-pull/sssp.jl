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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16053 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#16053, G, source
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#16089 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16090 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#16090, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#16055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16056 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#16067 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16088 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#16088, #delta#16055, #start#16056, D, G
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
    Finch.@finch_kernel function kernel_9e63771a5ea94538902d238953c290f2(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #delta#16055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16056 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16068 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16069 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16076 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#16068, #condition#16076, #delta#16055, #start#16056, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_efd0b2a9c19c4317a424908c7076d359(v0,v1,v2,v3,v4,v5,v6)
        v4[] <<Finch.initwrite(0)>>= 0
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 4
# arguments: #start#16056 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16068 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16091_stored#16092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16057 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16070 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16075 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16091_stored#16092, #D_bucket#16057, #G_T#16091, #G_stored#16093, #bucket#16068, #condition#16075, #delta#16055, #hi#16072, #lo#16071, #start#16056, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_a49bb527e44d42e294f7fd8ab8844e19(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18)
        v8[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v9[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v10 .= Inf
        for v19 = 1:v13
            v10[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v19] >= v8[]),(v3[v19] < v9[])),v3[v19],Inf)
        end
        v11 .= 0
        for v20 = 1:v18
            v11[] += !isequal(v10[v20],Inf)
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v4,v10,v5,v6,v1,v12,v2,v9,v8,v0,v3,v7
    end
end)

# block kernel 5
# arguments: #D_bucket#16057 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16091_stored#16092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16068 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16056 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#16058 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#16094 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#16095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#16096 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16091_stored#16092, #D_bucket#16057, #D_bucket_prev#16058, #G_T#16091, #G_stored#16093, #bucket#16068, #delta#16055, #hi#16072, #lo#16071, #push_pull_condition#16096, #start#16056, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
    Finch.@finch_kernel function kernel_9bc6f8adab2640a799d85e1c9bded162(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= Inf
        for v22 = 1:v15
            v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        v12[] <<Finch.initwrite(0.0)>>= (max(finch_size(v1,0),1) * max(min(finch_size(v0,0),v2[]),1))
        v13[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v3,0)),1) * max(v4[],1))
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v2,v0,v11,v1,v4,v5,v6,v7,v8,v14,v9,v10,v3
    end
end)

# block kernel 6
# arguments: #D_bucket#16057 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16091_stored#16092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16058 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#16093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16068 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16056 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16073 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#16291 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#16091_stored#16092, #D_bucket_prev#16058, #D_reached#16073, #G_T#16091, #G_stored#16093, #bucket#16068, #delta#16055, #hi#16072, #lo#16071, #start#16056, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.ShortCircuitScalar{Inf, Float64}()
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_ea3a75d24f3745a5a578d9148c421052(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= Inf
        for v22 = 1:v15
            v13 .= Inf
            for v23 = 1:v14
                v13[] <<min>>= (v0[v23] + v1[v23,v22])
            end
            if !isequal(v13[],Inf)
                v12[v22] <<min>>= v13[]
            end
        end
        return v2,v3,v12,v1,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 7
# arguments: #D_bucket#16057 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16091_stored#16092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16058 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16068 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16056 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16073 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#16091_stored#16092, #D_bucket_prev#16058, #D_reached#16073, #G_T#16091, #G_stored#16093, #bucket#16068, #delta#16055, #hi#16072, #lo#16071, #start#16056, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_c8740eed71f244bea77b4dce651ba618(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v12 .= Inf
        for v21 = 1:v13
            if !isequal(v0[v21],Inf)
                for v22 = 1:v15
                    if !isequal((v0[v21] + v1[v22,v21]),Inf)
                        v12[v22] <<min>>= (v0[v21] + v1[v22,v21])
                    end
                end
            end
        end
        return v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11,v1
    end
end)

# block kernel 8
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16073 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#16058 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16091_stored#16092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16068 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16056 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16057 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16070 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16075 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16091_stored#16092, #D_bucket#16057, #G_T#16091, #G_stored#16093, #bucket#16068, #condition#16075, #delta#16055, #hi#16072, #lo#16071, #start#16056, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
    Finch.@finch_kernel function kernel_c6ec85a5114743fc9602411804e0df7c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22)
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
        return v5,v12,v6,v7,v8,v14,v9,v3,v2,v10,v0,v11
    end
end)

# block kernel 9
# arguments: #bucket#16068 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#16056 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16091_stored#16092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16091 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#16069 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16076 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16091_stored#16092, #G_T#16091, #G_stored#16093, #bucket#16068, #condition#16076, #delta#16055, #start#16056, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
    Finch.@finch_kernel function kernel_740050b5aadd492abc19476e9fd31cf4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v0[] += 1
        v8 .= 0
        for v15 = 1:v10
            v8[] += Finch.and((v1[v15] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v15],Inf))
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v4,v5,v6,v0,v9,v3,v2,v1,v7
    end
end)

# block kernel 10
# arguments: #delta#16055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#16056 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16061 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#16064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16077 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16078 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16087 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#16064, #G_L#16061, #bucket#16077, #condition#16087, #delta#16055, #start#16056, D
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

# block kernel 11
# arguments: #start#16056 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16077 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16061 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#16057 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#16079 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16086 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16057, #G_H#16064, #G_L#16061, #bucket#16077, #condition#16086, #delta#16055, #hi#16081, #lo#16080, #start#16056, D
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

# block kernel 12
# arguments: #D_bucket#16057 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16061 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#16064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16077 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16056 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#16058 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16082 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16079 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16086 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#16057, #G_H#16064, #G_L#16061, #bucket#16077, #condition#16086, #delta#16055, #hi#16081, #lo#16080, #start#16056, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v15 = 1
        v16 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_536d5b035dee473689cdf69effb9e6e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v19,v20)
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
        for v23 = 1:v20
            v2[v23] <<min>>= v10[v23]
        end
        v0 .= Inf
        for v24 = 1:v16
            v0[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v24] >= v3[]),(v2[v24] < v4[])),v2[v24],Inf)
        end
        v11 .= 0
        for v25 = 1:v13
            v11[] += !isequal(v0[v25],v9[v25])
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v0,v5,v1,v6,v12,v7,v4,v3,v8,v2
    end
end)

# block kernel 13
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#16064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16077 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16056 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#16061 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#16057 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#16084 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#16078 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16087 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#16064, #G_L#16061, #bucket#16077, #condition#16087, #delta#16055, #start#16056, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v14 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_ebdb84a0e5d84e72895a1117c300cf21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
        v8 .= Inf
        for v19 = 1:v12
            v8[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v19] >= v1[]),(v0[v19] < v2[])),v0[v19],Inf)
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

# block kernel 14
# arguments: ##G_T#16097_stored#16098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16097 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16099 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16103 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16097_stored#16098, #G_T#16097, #G_stored#16099, #changed#16103, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f4c017cc1b194da2884ace7654698cfe(v0,v1,v2,v3,v4,v5)
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16097 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16097_stored#16098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16099 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#16104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#16100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#16101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#16102 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16097_stored#16098, #D_prev#16104, #G_T#16097, #G_stored#16099, #push_pull_condition#16102, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
    Finch.@finch_kernel function kernel_f0747f7d52df4bb28d42f3281e55af88(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5 .= Inf
        for v15 = 1:v9
            v5[v15] <<Finch.initwrite(Inf)>>= v0[v15]
        end
        v6[] <<Finch.initwrite(0.0)>>= (max(finch_size(v1,0),1) * max(min(finch_size(v0,0),v2[]),1))
        v7[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v3,0)),1) * max(v4[],1))
        v8[] <<Finch.initwrite(false)>>= (v6[] <= v7[])
        return v2,v5,v1,v4,v8,v0,v3
    end
end)

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16097 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16097_stored#16098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#16104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#16099 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#16554 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#16097_stored#16098, #D_prev#16104, #G_T#16097, #G_stored#16099, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.ShortCircuitScalar{Inf, Float64}()
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_b047f6b7fb834e6ca03643218e248642(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v6 .= Inf
        for v15 = 1:v9
            v7 .= Inf
            for v16 = 1:v8
                v7[] <<min>>= (v0[v16] + v1[v16,v15])
            end
            v6[v15] <<min>>= v7[]
        end
        return v2,v3,v1,v4,v0,v6,v5
    end
end)

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16097_stored#16098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#16104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16097 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16099 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#16097_stored#16098, #D_prev#16104, #G_T#16097, #G_stored#16099, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_1f5b65953a3c4d43902aced341b4e13e(v0,v1,v2,v3,v4,v5,v6,v7,v9)
        v6 .= Inf
        for v14 = 1:v7
            if !isequal(v0[v14],Inf)
                for v15 = 1:v9
                    v6[v15] <<min>>= (v0[v14] + v1[v15,v14])
                end
            end
        end
        return v2,v3,v4,v5,v0,v6,v1
    end
end)

# block kernel 18
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16104 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16097_stored#16098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16097 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16099 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16103 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16097_stored#16098, #G_T#16097, #G_stored#16099, #changed#16103, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_fb0a11cd04c3431aa7fa93d27cd2299f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v15 = 1:v9
            v0[v15] <<min>>= v1[v15]
        end
        v7 .= false
        for v16 = 1:v8
            v7[] |= !isequal(v0[v16],v2[v16])
        end
        return v3,v4,v5,v7,v0,v6
    end
end)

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
    local _init_arg_16053, D, _ok_16089, _condition_16090, _delta_16055, _start_16056, _ok_16067, _condition_16088, _bucket_16068, _remaining_16069, _condition_16076, _G_T_16091, _G_stored_16093, __G_T_16091_stored_16092, _lo_16071, _hi_16072, _D_bucket_16057, _count_16070, _condition_16075, _D_bucket_prev_16058, _push_pull_cost_16094, _push_pull_cost_16095, _push_pull_condition_16096, _D_reached_16073, _short_circuit_16291, _G_L_16061, _G_H_16064, _bucket_16077, _remaining_16078, _condition_16087, _lo_16080, _hi_16081, _count_16079, _condition_16086, _D_reached_16082, _D_reached_heavy_16084, _G_T_16097, _G_stored_16099, __G_T_16097_stored_16098, _changed_16103, _D_prev_16104, _push_pull_cost_16100, _push_pull_cost_16101, _push_pull_condition_16102, D_new, _short_circuit_16554
    glam_args = (G, source, )
    _init_arg_16053 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_16053, G, source, ) = kernel_117fd50f1597465fa13cff784eded2d4(G, source, _init_arg_16053)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16053[]))), Int(_init_arg_16053[])))
    _init_arg_16053 = glam_release!(_init_arg_16053, glam_args)
    _ok_16089 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_16090 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_16090, D, G, ) = kernel_240e2e50025a4b0a83bbc2d4594916e9(D, source, G, _ok_16089, _condition_16090, finch_size(G, 0), finch_size(G, 1))
    _ok_16089 = glam_release!(_ok_16089, glam_args)
    if _condition_16090[]
        _condition_16090 = glam_release!(_condition_16090, glam_args)
        _delta_16055 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_16056 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_16067 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_16088 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_16088, _delta_16055, _start_16056, D, G, ) = kernel_9e63771a5ea94538902d238953c290f2(D, G, _delta_16055, _start_16056, _ok_16067, _condition_16088, finch_size(D, 0), finch_size(G, 0), finch_size(G, 1))
        _ok_16067 = glam_release!(_ok_16067, glam_args)
        if _condition_16088[]
            _condition_16088 = glam_release!(_condition_16088, glam_args)
            _bucket_16068 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_16069 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_16076 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_16068, _condition_16076, _delta_16055, _start_16056, D, G, ) = kernel_efd0b2a9c19c4317a424908c7076d359(_delta_16055, _start_16056, D, G, _bucket_16068, _remaining_16069, _condition_16076)
            _remaining_16069 = glam_release!(_remaining_16069, glam_args)
            _G_T_16091 = glam_transpose(G, (1, 0,))
            _G_stored_16093 = glam_dimension_size(G, 1)
            __G_T_16091_stored_16092 = glam_dimension_size(_G_T_16091, 1)
            while _condition_16076[]
                _condition_16076 = glam_release!(_condition_16076, glam_args)
                _lo_16071 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16072 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16057 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_16070 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16075 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_16091_stored_16092, _D_bucket_16057, _G_T_16091, _G_stored_16093, _bucket_16068, _condition_16075, _delta_16055, _hi_16072, _lo_16071, _start_16056, D, G, ) = kernel_a49bb527e44d42e294f7fd8ab8844e19(_start_16056, _bucket_16068, _delta_16055, D, __G_T_16091_stored_16092, _G_T_16091, _G_stored_16093, G, _lo_16071, _hi_16072, _D_bucket_16057, _count_16070, _condition_16075, finch_size(D, 0), finch_size(_D_bucket_16057, 0))
                _count_16070 = glam_release!(_count_16070, glam_args)
                while _condition_16075[]
                    _condition_16075 = glam_release!(_condition_16075, glam_args)
                    _D_bucket_prev_16058 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16057, 0), ))
                    _push_pull_cost_16094 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_16095 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_16096 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_16091_stored_16092, _D_bucket_16057, _D_bucket_prev_16058, _G_T_16091, _G_stored_16093, _bucket_16068, _delta_16055, _hi_16072, _lo_16071, _push_pull_condition_16096, _start_16056, D, G, ) = kernel_9bc6f8adab2640a799d85e1c9bded162(_D_bucket_16057, _G_T_16091, __G_T_16091_stored_16092, G, _G_stored_16093, _bucket_16068, _delta_16055, _hi_16072, _lo_16071, _start_16056, D, _D_bucket_prev_16058, _push_pull_cost_16094, _push_pull_cost_16095, _push_pull_condition_16096, finch_size(_D_bucket_16057, 0))
                    _push_pull_cost_16094 = glam_release!(_push_pull_cost_16094, glam_args)
                    _push_pull_cost_16095 = glam_release!(_push_pull_cost_16095, glam_args)
                    if _push_pull_condition_16096[]
                        _push_pull_condition_16096 = glam_release!(_push_pull_condition_16096, glam_args)
                        _D_reached_16073 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_16091, 0), ))
                        _short_circuit_16291 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_16091_stored_16092, _D_bucket_prev_16058, _D_reached_16073, _G_T_16091, _G_stored_16093, _bucket_16068, _delta_16055, _hi_16072, _lo_16071, _start_16056, D, G, ) = kernel_ea3a75d24f3745a5a578d9148c421052(_D_bucket_16057, _G_T_16091, __G_T_16091_stored_16092, _D_bucket_prev_16058, _G_stored_16093, _bucket_16068, _delta_16055, _hi_16072, _lo_16071, _start_16056, D, G, _D_reached_16073, _short_circuit_16291, finch_size(_D_bucket_16057, 0), finch_size(_G_T_16091, 0))
                        _D_bucket_16057 = glam_release!(_D_bucket_16057, glam_args)
                        _short_circuit_16291 = glam_release!(_short_circuit_16291, glam_args)
                    else
                        _push_pull_condition_16096 = glam_release!(_push_pull_condition_16096, glam_args)
                        _D_reached_16073 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                        (__G_T_16091_stored_16092, _D_bucket_prev_16058, _D_reached_16073, _G_T_16091, _G_stored_16093, _bucket_16068, _delta_16055, _hi_16072, _lo_16071, _start_16056, D, G, ) = kernel_c8740eed71f244bea77b4dce651ba618(_D_bucket_16057, G, __G_T_16091_stored_16092, _D_bucket_prev_16058, _G_T_16091, _G_stored_16093, _bucket_16068, _delta_16055, _hi_16072, _lo_16071, _start_16056, D, _D_reached_16073, finch_size(_D_bucket_16057, 0), finch_size(G, 1))
                        _D_bucket_16057 = glam_release!(_D_bucket_16057, glam_args)
                    end
                    _D_bucket_16057 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_16070 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16075 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_16091_stored_16092, _D_bucket_16057, _G_T_16091, _G_stored_16093, _bucket_16068, _condition_16075, _delta_16055, _hi_16072, _lo_16071, _start_16056, D, G, ) = kernel_c6ec85a5114743fc9602411804e0df7c(D, _D_reached_16073, _lo_16071, _hi_16072, _D_bucket_prev_16058, __G_T_16091_stored_16092, _G_T_16091, _G_stored_16093, _bucket_16068, _delta_16055, _start_16056, G, _D_bucket_16057, _count_16070, _condition_16075, finch_size(D, 0), finch_size(_D_reached_16073, 0), finch_size(_D_bucket_16057, 0))
                    _D_bucket_prev_16058 = glam_release!(_D_bucket_prev_16058, glam_args)
                    _D_reached_16073 = glam_release!(_D_reached_16073, glam_args)
                    _count_16070 = glam_release!(_count_16070, glam_args)
                end
                _condition_16075 = glam_release!(_condition_16075, glam_args)
                _remaining_16069 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16076 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_16091_stored_16092, _G_T_16091, _G_stored_16093, _bucket_16068, _condition_16076, _delta_16055, _start_16056, D, G, ) = kernel_740050b5aadd492abc19476e9fd31cf4(_bucket_16068, D, _start_16056, _delta_16055, __G_T_16091_stored_16092, _G_T_16091, _G_stored_16093, G, _remaining_16069, _condition_16076, finch_size(D, 0))
                _D_bucket_16057 = glam_release!(_D_bucket_16057, glam_args)
                _hi_16072 = glam_release!(_hi_16072, glam_args)
                _lo_16071 = glam_release!(_lo_16071, glam_args)
                _remaining_16069 = glam_release!(_remaining_16069, glam_args)
            end
            _condition_16076 = glam_release!(_condition_16076, glam_args)
            __G_T_16091_stored_16092 = glam_release!(__G_T_16091_stored_16092, glam_args)
            _G_T_16091 = glam_release!(_G_T_16091, glam_args)
            _G_stored_16093 = glam_release!(_G_stored_16093, glam_args)
            _bucket_16068 = glam_release!(_bucket_16068, glam_args)
            _delta_16055 = glam_release!(_delta_16055, glam_args)
            _start_16056 = glam_release!(_start_16056, glam_args)
        else
            _condition_16088 = glam_release!(_condition_16088, glam_args)
            _G_L_16061 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_16064 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_16077 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_16078 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_16087 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_16064, _G_L_16061, _bucket_16077, _condition_16087, _delta_16055, _start_16056, D, ) = kernel_0e8a3c99ab32444dbdd4f58faeb081c6(_delta_16055, G, _start_16056, D, _G_L_16061, _G_H_16064, _bucket_16077, _remaining_16078, _condition_16087, finch_size(G, 0), finch_size(G, 1))
            _remaining_16078 = glam_release!(_remaining_16078, glam_args)
            while _condition_16087[]
                _condition_16087 = glam_release!(_condition_16087, glam_args)
                _lo_16080 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16081 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_16057 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_16079 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16086 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_16057, _G_H_16064, _G_L_16061, _bucket_16077, _condition_16086, _delta_16055, _hi_16081, _lo_16080, _start_16056, D, ) = kernel_85988924f0be4c56a75dad44cfd2140f(_start_16056, _bucket_16077, _delta_16055, D, _G_H_16064, _G_L_16061, _lo_16080, _hi_16081, _D_bucket_16057, _count_16079, _condition_16086, finch_size(D, 0), finch_size(_D_bucket_16057, 0))
                _count_16079 = glam_release!(_count_16079, glam_args)
                while _condition_16086[]
                    _condition_16086 = glam_release!(_condition_16086, glam_args)
                    _D_bucket_prev_16058 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_16057, 0), ))
                    _D_reached_16082 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_16057, 0), ))
                    _count_16079 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16086 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_bucket_prev_16058, _D_bucket_16057 = _D_bucket_16057, _D_bucket_prev_16058
                    (_D_bucket_16057, _G_H_16064, _G_L_16061, _bucket_16077, _condition_16086, _delta_16055, _hi_16081, _lo_16080, _start_16056, D, ) = kernel_536d5b035dee473689cdf69effb9e6e5(_D_bucket_16057, _G_L_16061, D, _lo_16080, _hi_16081, _G_H_16064, _bucket_16077, _delta_16055, _start_16056, _D_bucket_prev_16058, _D_reached_16082, _count_16079, _condition_16086, finch_size(_D_bucket_16057, 0), finch_size(_G_L_16061, 1), finch_size(D, 0), finch_size(_D_bucket_prev_16058, 0), finch_size(_D_reached_16082, 0))
                    _D_bucket_prev_16058 = glam_release!(_D_bucket_prev_16058, glam_args)
                    _D_reached_16082 = glam_release!(_D_reached_16082, glam_args)
                    _count_16079 = glam_release!(_count_16079, glam_args)
                end
                _condition_16086 = glam_release!(_condition_16086, glam_args)
                _D_bucket_16057 = glam_release!(_D_bucket_16057, glam_args)
                _D_bucket_16057 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_heavy_16084 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _remaining_16078 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16087 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_16064, _G_L_16061, _bucket_16077, _condition_16087, _delta_16055, _start_16056, D, ) = kernel_ebdb84a0e5d84e72895a1117c300cf21(D, _lo_16080, _hi_16081, _G_H_16064, _bucket_16077, _start_16056, _delta_16055, _G_L_16061, _D_bucket_16057, _D_reached_heavy_16084, _remaining_16078, _condition_16087, finch_size(D, 0), finch_size(_G_H_16064, 1), finch_size(_D_bucket_16057, 0), finch_size(_D_reached_heavy_16084, 0))
                _D_bucket_16057 = glam_release!(_D_bucket_16057, glam_args)
                _D_reached_heavy_16084 = glam_release!(_D_reached_heavy_16084, glam_args)
                _hi_16081 = glam_release!(_hi_16081, glam_args)
                _lo_16080 = glam_release!(_lo_16080, glam_args)
                _remaining_16078 = glam_release!(_remaining_16078, glam_args)
            end
            _condition_16087 = glam_release!(_condition_16087, glam_args)
            _G_H_16064 = glam_release!(_G_H_16064, glam_args)
            _G_L_16061 = glam_release!(_G_L_16061, glam_args)
            _bucket_16077 = glam_release!(_bucket_16077, glam_args)
            _delta_16055 = glam_release!(_delta_16055, glam_args)
            _start_16056 = glam_release!(_start_16056, glam_args)
        end
    else
        _condition_16090 = glam_release!(_condition_16090, glam_args)
        _G_T_16097 = glam_transpose(G, (1, 0,))
        _G_stored_16099 = glam_dimension_size(G, 1)
        __G_T_16097_stored_16098 = glam_dimension_size(_G_T_16097, 1)
        _changed_16103 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_16097_stored_16098, _G_T_16097, _G_stored_16099, _changed_16103, D, G, ) = kernel_f4c017cc1b194da2884ace7654698cfe(__G_T_16097_stored_16098, _G_T_16097, _G_stored_16099, D, G, _changed_16103)
        while _changed_16103[]
            _changed_16103 = glam_release!(_changed_16103, glam_args)
            _D_prev_16104 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _push_pull_cost_16100 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_16101 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_16102 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_16097_stored_16098, _D_prev_16104, _G_T_16097, _G_stored_16099, _push_pull_condition_16102, D, G, ) = kernel_f0747f7d52df4bb28d42f3281e55af88(D, _G_T_16097, __G_T_16097_stored_16098, G, _G_stored_16099, _D_prev_16104, _push_pull_cost_16100, _push_pull_cost_16101, _push_pull_condition_16102, finch_size(D, 0))
            _push_pull_cost_16100 = glam_release!(_push_pull_cost_16100, glam_args)
            _push_pull_cost_16101 = glam_release!(_push_pull_cost_16101, glam_args)
            if _push_pull_condition_16102[]
                _push_pull_condition_16102 = glam_release!(_push_pull_condition_16102, glam_args)
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_16097, 0), ))
                _short_circuit_16554 = Finch.ShortCircuitScalar{Inf, Float64}()
                (__G_T_16097_stored_16098, _D_prev_16104, _G_T_16097, _G_stored_16099, D, D_new, G, ) = kernel_b047f6b7fb834e6ca03643218e248642(D, _G_T_16097, __G_T_16097_stored_16098, _D_prev_16104, _G_stored_16099, G, D_new, _short_circuit_16554, finch_size(D, 0), finch_size(_G_T_16097, 0))
                _short_circuit_16554 = glam_release!(_short_circuit_16554, glam_args)
            else
                _push_pull_condition_16102 = glam_release!(_push_pull_condition_16102, glam_args)
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                (__G_T_16097_stored_16098, _D_prev_16104, _G_T_16097, _G_stored_16099, D, D_new, G, ) = kernel_1f5b65953a3c4d43902aced341b4e13e(D, G, __G_T_16097_stored_16098, _D_prev_16104, _G_T_16097, _G_stored_16099, D_new, finch_size(D, 0), finch_size(G, 1))
            end
            _changed_16103 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_16097_stored_16098, _G_T_16097, _G_stored_16099, _changed_16103, D, G, ) = kernel_fb0a11cd04c3431aa7fa93d27cd2299f(D, D_new, _D_prev_16104, __G_T_16097_stored_16098, _G_T_16097, _G_stored_16099, G, _changed_16103, finch_size(D, 0), finch_size(D_new, 0))
            _D_prev_16104 = glam_release!(_D_prev_16104, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_16103 = glam_release!(_changed_16103, glam_args)
        __G_T_16097_stored_16098 = glam_release!(__G_T_16097_stored_16098, glam_args)
        _G_T_16097 = glam_release!(_G_T_16097, glam_args)
        _G_stored_16099 = glam_release!(_G_stored_16099, glam_args)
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
