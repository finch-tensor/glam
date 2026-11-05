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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#16050 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#16050, D_new, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_57683d3fd6e949dcba6a50f5b72fe00c(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v3,v1,v0,v2
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#16080 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16081 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#16081, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_82a7df49c6e041ec8531ee4d489925b0(v0,v1,v2,v3,v4,v5,v7,v8)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v4 .= true
        for v10 = 1:v7
            for v11 = 1:v8
                v4[] &= (0 <= v2[v11,v10])
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v0,v3,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#16052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16053 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#16064 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#16079 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#16079, #delta#16052, #start#16053, D, G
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
# arguments: #delta#16052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16053 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16065 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16066 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16071 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#16065, #condition#16071, #delta#16052, #start#16053, D, G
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
# arguments: #start#16053 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16065 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16082_stored#16084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16082 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16085 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16068 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16069 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#16054 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16067 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16070 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16082_stored#16084, #D_frontier#16054, #G_T#16082, #G_stored#16085, #bucket#16065, #condition#16070, #delta#16052, #hi#16069, #lo#16068, #start#16053, D, G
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
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_8cf618ee5dcd4e2a9536faac8a7d3d52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18)
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v10 .= Inf
        for v19 = 1:v13
            if !isequal(ifelse(Finch.and((v3[v19] >= v8[]),(v3[v19] < v9[])),v3[v19],Inf),Inf)
                v10[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v19] >= v8[]),(v3[v19] < v9[])),v3[v19],Inf)
            end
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
# arguments: #G_T#16082 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#16054_stored#16083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16082_stored#16084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16085 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#16054 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#16065 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16069 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16068 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16053 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#16086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#16087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#16088 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16082_stored#16084, #D_frontier#16054, #G_T#16082, #G_stored#16085, #bucket#16065, #delta#16052, #hi#16069, #lo#16068, #push_pull_condition#16088, #start#16053, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_25a29276af6040248deba6b3b38a5054(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v2,v5,v0,v4,v6,v7,v8,v9,v14,v10,v11,v3
    end
end)

# block kernel 6
# arguments: #D_frontier#16054 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#16082 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16082_stored#16084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#16085 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16065 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16069 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16068 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16053 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#16055 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#16291 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#16082_stored#16084, #D_reached#16055, #G_T#16082, #G_stored#16085, #bucket#16065, #delta#16052, #hi#16069, #lo#16068, #start#16053, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_ebf09602be044ace86702cb998c88023(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v20 = 1:v14
            v12 .= Inf
            for v21 = 1:v13
                v12[] <<min>>= (v0[Finch.follow(v21)] + v1[v21,v20])
            end
            if !isequal(v12[],Inf)
                v11[v20] <<min>>= v12[]
            end
        end
        return v2,v11,v1,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 7
# arguments: #D_frontier#16054 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16082_stored#16084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16082 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16085 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16065 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16069 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#16068 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16053 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#16055 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#16082_stored#16084, #D_reached#16055, #G_T#16082, #G_stored#16085, #bucket#16065, #delta#16052, #hi#16069, #lo#16068, #start#16053, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_82938f0f52fb45c78ab633e68675cfac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= Inf
        for v19 = 1:v12
            if !isequal(v0[v19],Inf)
                for v20 = 1:v14
                    if !isequal((v0[v19] + v1[v20,v19]),Inf)
                        v11[v20] <<min>>= (v0[v19] + v1[v20,v19])
                    end
                end
            end
        end
        return v2,v11,v3,v4,v5,v6,v7,v8,v9,v10,v1
    end
end)

# block kernel 8
# arguments: #D_reached#16055 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#16068 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16069 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16082_stored#16084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16082 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16085 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#16065 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16053 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#16054 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16067 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16070 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16082_stored#16084, #D_frontier#16054, #G_T#16082, #G_stored#16085, #bucket#16065, #condition#16070, #delta#16052, #hi#16069, #lo#16068, #start#16053, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_c11bdd9cdca9445081e4c4338a58a3d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v20)
        v11 .= Inf
        for v21 = 1:v14
            if !isequal(ifelse(Finch.and(Finch.and((v0[v21] >= v1[]),(v0[v21] < v2[])),!isequal(min(v0[v21],v3[v21]),v3[v21])),v0[v21],Inf),Inf)
                v11[v21] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v21] >= v1[]),(v0[v21] < v2[])),!isequal(min(v0[v21],v3[v21]),v3[v21])),v0[v21],Inf)
            end
        end
        for v22 = 1:v14
            v3[v22] <<min>>= v0[v22]
        end
        v12 .= 0
        for v23 = 1:v20
            v12[] += !isequal(v11[v23],Inf)
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        return v4,v11,v5,v6,v7,v13,v8,v2,v1,v9,v3,v10
    end
end)

# block kernel 9
# arguments: #bucket#16065 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#16053 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#16082_stored#16084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16082 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16085 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#16066 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16071 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16082_stored#16084, #G_T#16082, #G_stored#16085, #bucket#16065, #condition#16071, #delta#16052, #start#16053, D, G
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
    Finch.@finch_kernel function kernel_b0942b15ba914f928740a5e08cfc16e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #delta#16052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#16053 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#16058 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#16061 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16072 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#16073 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16078 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#16061, #G_L#16058, #bucket#16072, #condition#16078, #delta#16052, #start#16053, D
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

# block kernel 11
# arguments: #start#16053 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#16072 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16061 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#16058 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16076 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#16054 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16074 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16077 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#16054, #G_H#16061, #G_L#16058, #bucket#16072, #condition#16077, #delta#16052, #hi#16076, #lo#16075, #start#16053, D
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

# block kernel 12
# arguments: #D_frontier#16054 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#16058 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#16075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16076 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#16061 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16072 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#16052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#16053 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#16055 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#16074 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16077 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#16054, #G_H#16061, #G_L#16058, #bucket#16072, #condition#16077, #delta#16052, #hi#16076, #lo#16075, #start#16053, D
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

# block kernel 13
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#16075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#16076 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#16061 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#16072 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#16053 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#16052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#16058 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#16054 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#16055 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#16073 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#16078 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#16061, #G_L#16058, #bucket#16072, #condition#16078, #delta#16052, #start#16053, D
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

# block kernel 14
# arguments: ##G_T#16089_stored#16090 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16089 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16091 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#16095 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16089_stored#16090, #G_T#16089, #G_stored#16091, #changed#16095, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3c4c217ec37040f79782ed4d44f067a4(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v6,v3,v4,v5
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16089 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16089_stored#16090 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16091 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#16096 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#16099 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#16092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#16093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#16094 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16089_stored#16090, #D_new_prev#16099, #D_prev#16096, #G_T#16089, #G_stored#16091, #push_pull_condition#16094, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_d7ac8db99a084ed5ab30df46ff7460a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v6 .= Inf
        for v19 = 1:v11
            v6[v19] <<Finch.initwrite(Inf)>>= v0[v19]
        end
        v7 .= Inf
        for v20 = 1:v12
            v7[v20] <<Finch.initwrite(Inf)>>= v1[v20]
        end
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= (max(finch_size(v2,0),1) * max(min(finch_size(v0,0),v3[]),1))
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v4,0)),1) * max(v5[],1))
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v8[] <= v9[])
        return v3,v7,v6,v2,v5,v10,v0,v4
    end
end)

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16089 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16089_stored#16090 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#16099 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16096 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#16091 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#16552 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#16089_stored#16090, #D_new_prev#16099, #D_prev#16096, #G_T#16089, #G_stored#16091, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.ShortCircuitScalar{Inf, Float64}()
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_e5f51d947cf7412dbad1d5946032ba46(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= Inf
        for v17 = 1:v10
            v8 .= Inf
            for v18 = 1:v9
                v8[] <<min>>= (v0[v18] + v1[v18,v17])
            end
            v7[v17] <<min>>= v8[]
        end
        return v2,v3,v4,v1,v5,v0,v7,v6
    end
end)

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#16089_stored#16090 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#16099 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16096 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#16089 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16091 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#16089_stored#16090, #D_new_prev#16099, #D_prev#16096, #G_T#16089, #G_stored#16091, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_5267cb9a125949148e4ac3eb80285b0d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        v7 .= Inf
        for v16 = 1:v8
            if !isequal(v0[v16],Inf)
                for v17 = 1:v10
                    v7[v17] <<min>>= (v0[v16] + v1[v17,v16])
                end
            end
        end
        return v2,v3,v4,v5,v6,v0,v7,v1
    end
end)

# block kernel 18
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#16096 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#16099 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#16089_stored#16090 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#16089 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16091 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_changed#16098 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#16101 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#16095 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#16089_stored#16090, #G_T#16089, #G_stored#16091, #changed#16095, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_09aafd49f1544e9f846a270e576397b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        for v19 = 1:v12
            v0[v19] <<min>>= v1[v19]
        end
        v8 .= false
        for v20 = 1:v11
            v8[] |= !isequal(v0[v20],v2[v20])
        end
        v9 .= false
        for v21 = 1:v12
            v9[] |= !isequal(v1[v21],v3[v21])
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= Finch.or(v8[],v9[])
        return v4,v5,v6,v10,v0,v1,v7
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
    local _init_arg_16050, D_new, D, _ok_16080, _condition_16081, _delta_16052, _start_16053, _ok_16064, _condition_16079, _bucket_16065, _remaining_16066, _condition_16071, _G_T_16082, _G_stored_16085, __G_T_16082_stored_16084, _lo_16068, _hi_16069, _D_frontier_16054, _count_16067, _condition_16070, __D_frontier_16054_stored_16083, _push_pull_cost_16086, _push_pull_cost_16087, _push_pull_condition_16088, _D_reached_16055, _short_circuit_16291, _G_L_16058, _G_H_16061, _bucket_16072, _remaining_16073, _condition_16078, _lo_16075, _hi_16076, _count_16074, _condition_16077, _G_T_16089, _G_stored_16091, __G_T_16089_stored_16090, _changed_16095, _D_prev_16096, _D_new_prev_16099, _push_pull_cost_16092, _push_pull_cost_16093, _push_pull_condition_16094, _short_circuit_16552, _D_changed_16098, _D_new_changed_16101
    glam_args = (G, source, )
    _init_arg_16050 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_16050, D_new, G, source, ) = kernel_57683d3fd6e949dcba6a50f5b72fe00c(G, D_new, source, _init_arg_16050)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_16050[]))), Int(_init_arg_16050[])))
    _init_arg_16050 = glam_release!(_init_arg_16050, glam_args)
    _ok_16080 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_16081 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_16081, D, D_new, G, ) = kernel_82a7df49c6e041ec8531ee4d489925b0(D, source, G, D_new, _ok_16080, _condition_16081, finch_size(G, 0), finch_size(G, 1))
    _ok_16080 = glam_release!(_ok_16080, glam_args)
    if _condition_16081[]
        _condition_16081 = glam_release!(_condition_16081, glam_args)
        _delta_16052 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_16053 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_16064 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_16079 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_16079, _delta_16052, _start_16053, D, G, ) = kernel_0eb95c175ab3440abf5669fd7959a308(D, G, _delta_16052, _start_16053, _ok_16064, _condition_16079, finch_size(D, 0), finch_size(G, 0), finch_size(G, 1))
        _ok_16064 = glam_release!(_ok_16064, glam_args)
        if _condition_16079[]
            _condition_16079 = glam_release!(_condition_16079, glam_args)
            _bucket_16065 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_16066 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_16071 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_16065, _condition_16071, _delta_16052, _start_16053, D, G, ) = kernel_56a55293a58a4299ba6ab328507cda1e(_delta_16052, _start_16053, D, G, _bucket_16065, _remaining_16066, _condition_16071)
            _remaining_16066 = glam_release!(_remaining_16066, glam_args)
            _G_T_16082 = glam_transpose(G, (1, 0,))
            _G_stored_16085 = glam_dimension_size(G, 1)
            __G_T_16082_stored_16084 = glam_dimension_size(_G_T_16082, 1)
            while _condition_16071[]
                _condition_16071 = glam_release!(_condition_16071, glam_args)
                _lo_16068 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16069 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_16054 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_16067 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16070 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_16082_stored_16084, _D_frontier_16054, _G_T_16082, _G_stored_16085, _bucket_16065, _condition_16070, _delta_16052, _hi_16069, _lo_16068, _start_16053, D, G, ) = kernel_8cf618ee5dcd4e2a9536faac8a7d3d52(_start_16053, _bucket_16065, _delta_16052, D, __G_T_16082_stored_16084, _G_T_16082, _G_stored_16085, G, _lo_16068, _hi_16069, _D_frontier_16054, _count_16067, _condition_16070, finch_size(D, 0), finch_size(_D_frontier_16054, 0))
                _count_16067 = glam_release!(_count_16067, glam_args)
                while _condition_16070[]
                    _condition_16070 = glam_release!(_condition_16070, glam_args)
                    __D_frontier_16054_stored_16083 = glam_dimension_size(_D_frontier_16054, 0)
                    _push_pull_cost_16086 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_16087 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_16088 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_16082_stored_16084, _D_frontier_16054, _G_T_16082, _G_stored_16085, _bucket_16065, _delta_16052, _hi_16069, _lo_16068, _push_pull_condition_16088, _start_16053, D, G, ) = kernel_25a29276af6040248deba6b3b38a5054(_G_T_16082, __D_frontier_16054_stored_16083, __G_T_16082_stored_16084, G, _G_stored_16085, _D_frontier_16054, _bucket_16065, _delta_16052, _hi_16069, _lo_16068, _start_16053, D, _push_pull_cost_16086, _push_pull_cost_16087, _push_pull_condition_16088)
                    __D_frontier_16054_stored_16083 = glam_release!(__D_frontier_16054_stored_16083, glam_args)
                    _push_pull_cost_16086 = glam_release!(_push_pull_cost_16086, glam_args)
                    _push_pull_cost_16087 = glam_release!(_push_pull_cost_16087, glam_args)
                    if _push_pull_condition_16088[]
                        _push_pull_condition_16088 = glam_release!(_push_pull_condition_16088, glam_args)
                        _D_reached_16055 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_16082, 0), ))
                        _short_circuit_16291 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_16082_stored_16084, _D_reached_16055, _G_T_16082, _G_stored_16085, _bucket_16065, _delta_16052, _hi_16069, _lo_16068, _start_16053, D, G, ) = kernel_ebf09602be044ace86702cb998c88023(_D_frontier_16054, _G_T_16082, __G_T_16082_stored_16084, _G_stored_16085, _bucket_16065, _delta_16052, _hi_16069, _lo_16068, _start_16053, D, G, _D_reached_16055, _short_circuit_16291, finch_size(_D_frontier_16054, 0), finch_size(_G_T_16082, 0))
                        _D_frontier_16054 = glam_release!(_D_frontier_16054, glam_args)
                        _short_circuit_16291 = glam_release!(_short_circuit_16291, glam_args)
                    else
                        _push_pull_condition_16088 = glam_release!(_push_pull_condition_16088, glam_args)
                        _D_reached_16055 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        (__G_T_16082_stored_16084, _D_reached_16055, _G_T_16082, _G_stored_16085, _bucket_16065, _delta_16052, _hi_16069, _lo_16068, _start_16053, D, G, ) = kernel_82938f0f52fb45c78ab633e68675cfac(_D_frontier_16054, G, __G_T_16082_stored_16084, _G_T_16082, _G_stored_16085, _bucket_16065, _delta_16052, _hi_16069, _lo_16068, _start_16053, D, _D_reached_16055, finch_size(_D_frontier_16054, 0), finch_size(G, 1))
                        _D_frontier_16054 = glam_release!(_D_frontier_16054, glam_args)
                    end
                    _D_frontier_16054 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_reached_16055, 0), ))
                    _count_16067 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16070 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_16082_stored_16084, _D_frontier_16054, _G_T_16082, _G_stored_16085, _bucket_16065, _condition_16070, _delta_16052, _hi_16069, _lo_16068, _start_16053, D, G, ) = kernel_c11bdd9cdca9445081e4c4338a58a3d4(_D_reached_16055, _lo_16068, _hi_16069, D, __G_T_16082_stored_16084, _G_T_16082, _G_stored_16085, _bucket_16065, _delta_16052, _start_16053, G, _D_frontier_16054, _count_16067, _condition_16070, finch_size(_D_reached_16055, 0), finch_size(_D_frontier_16054, 0))
                    _D_reached_16055 = glam_release!(_D_reached_16055, glam_args)
                    _count_16067 = glam_release!(_count_16067, glam_args)
                end
                _condition_16070 = glam_release!(_condition_16070, glam_args)
                _remaining_16066 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16071 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_16082_stored_16084, _G_T_16082, _G_stored_16085, _bucket_16065, _condition_16071, _delta_16052, _start_16053, D, G, ) = kernel_b0942b15ba914f928740a5e08cfc16e8(_bucket_16065, D, _start_16053, _delta_16052, __G_T_16082_stored_16084, _G_T_16082, _G_stored_16085, G, _remaining_16066, _condition_16071, finch_size(D, 0))
                _D_frontier_16054 = glam_release!(_D_frontier_16054, glam_args)
                _hi_16069 = glam_release!(_hi_16069, glam_args)
                _lo_16068 = glam_release!(_lo_16068, glam_args)
                _remaining_16066 = glam_release!(_remaining_16066, glam_args)
            end
            _condition_16071 = glam_release!(_condition_16071, glam_args)
            __G_T_16082_stored_16084 = glam_release!(__G_T_16082_stored_16084, glam_args)
            _G_T_16082 = glam_release!(_G_T_16082, glam_args)
            _G_stored_16085 = glam_release!(_G_stored_16085, glam_args)
            _bucket_16065 = glam_release!(_bucket_16065, glam_args)
            _delta_16052 = glam_release!(_delta_16052, glam_args)
            _start_16053 = glam_release!(_start_16053, glam_args)
        else
            _condition_16079 = glam_release!(_condition_16079, glam_args)
            _G_L_16058 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_16061 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_16072 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_16073 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_16078 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_16061, _G_L_16058, _bucket_16072, _condition_16078, _delta_16052, _start_16053, D, ) = kernel_93ed271daaf1428096dbc8d7e76e8c77(_delta_16052, G, _start_16053, D, _G_L_16058, _G_H_16061, _bucket_16072, _remaining_16073, _condition_16078, finch_size(G, 0), finch_size(G, 1))
            _remaining_16073 = glam_release!(_remaining_16073, glam_args)
            while _condition_16078[]
                _condition_16078 = glam_release!(_condition_16078, glam_args)
                _lo_16075 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_16076 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_16054 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_16074 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16077 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_16054, _G_H_16061, _G_L_16058, _bucket_16072, _condition_16077, _delta_16052, _hi_16076, _lo_16075, _start_16053, D, ) = kernel_fbaf0fda70c34df0baaec2ddd4f95485(_start_16053, _bucket_16072, _delta_16052, D, _G_H_16061, _G_L_16058, _lo_16075, _hi_16076, _D_frontier_16054, _count_16074, _condition_16077, finch_size(D, 0), finch_size(_D_frontier_16054, 0))
                _count_16074 = glam_release!(_count_16074, glam_args)
                while _condition_16077[]
                    _condition_16077 = glam_release!(_condition_16077, glam_args)
                    _D_reached_16055 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_frontier_16054, 0), ))
                    _count_16074 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_16077 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (_D_frontier_16054, _G_H_16061, _G_L_16058, _bucket_16072, _condition_16077, _delta_16052, _hi_16076, _lo_16075, _start_16053, D, ) = kernel_9c806112ac9d402780416b91bc369d23(_D_frontier_16054, _G_L_16058, _lo_16075, _hi_16076, D, _G_H_16061, _bucket_16072, _delta_16052, _start_16053, _D_reached_16055, _count_16074, _condition_16077, finch_size(_D_frontier_16054, 0), finch_size(_G_L_16058, 1), finch_size(_D_reached_16055, 0))
                    _D_reached_16055 = glam_release!(_D_reached_16055, glam_args)
                    _count_16074 = glam_release!(_count_16074, glam_args)
                end
                _condition_16077 = glam_release!(_condition_16077, glam_args)
                _D_frontier_16054 = glam_release!(_D_frontier_16054, glam_args)
                _D_frontier_16054 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_16055 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _remaining_16073 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_16078 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_16061, _G_L_16058, _bucket_16072, _condition_16078, _delta_16052, _start_16053, D, ) = kernel_46ba9e8b7286428190da5eec2baed298(D, _lo_16075, _hi_16076, _G_H_16061, _bucket_16072, _start_16053, _delta_16052, _G_L_16058, _D_frontier_16054, _D_reached_16055, _remaining_16073, _condition_16078, finch_size(D, 0), finch_size(_G_H_16061, 1), finch_size(_D_frontier_16054, 0), finch_size(_D_reached_16055, 0))
                _D_frontier_16054 = glam_release!(_D_frontier_16054, glam_args)
                _D_reached_16055 = glam_release!(_D_reached_16055, glam_args)
                _hi_16076 = glam_release!(_hi_16076, glam_args)
                _lo_16075 = glam_release!(_lo_16075, glam_args)
                _remaining_16073 = glam_release!(_remaining_16073, glam_args)
            end
            _condition_16078 = glam_release!(_condition_16078, glam_args)
            _G_H_16061 = glam_release!(_G_H_16061, glam_args)
            _G_L_16058 = glam_release!(_G_L_16058, glam_args)
            _bucket_16072 = glam_release!(_bucket_16072, glam_args)
            _delta_16052 = glam_release!(_delta_16052, glam_args)
            _start_16053 = glam_release!(_start_16053, glam_args)
        end
    else
        _condition_16081 = glam_release!(_condition_16081, glam_args)
        _G_T_16089 = glam_transpose(G, (1, 0,))
        _G_stored_16091 = glam_dimension_size(G, 1)
        __G_T_16089_stored_16090 = glam_dimension_size(_G_T_16089, 1)
        _changed_16095 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_16089_stored_16090, _G_T_16089, _G_stored_16091, _changed_16095, D, D_new, G, ) = kernel_3c4c217ec37040f79782ed4d44f067a4(__G_T_16089_stored_16090, _G_T_16089, _G_stored_16091, D, D_new, G, _changed_16095)
        while _changed_16095[]
            _changed_16095 = glam_release!(_changed_16095, glam_args)
            _D_prev_16096 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), ))
            _D_new_prev_16099 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D_new, 0), ))
            _push_pull_cost_16092 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_16093 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_16094 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_16089_stored_16090, _D_new_prev_16099, _D_prev_16096, _G_T_16089, _G_stored_16091, _push_pull_condition_16094, D, G, ) = kernel_d7ac8db99a084ed5ab30df46ff7460a4(D, D_new, _G_T_16089, __G_T_16089_stored_16090, G, _G_stored_16091, _D_prev_16096, _D_new_prev_16099, _push_pull_cost_16092, _push_pull_cost_16093, _push_pull_condition_16094, finch_size(D, 0), finch_size(D_new, 0))
            _push_pull_cost_16092 = glam_release!(_push_pull_cost_16092, glam_args)
            _push_pull_cost_16093 = glam_release!(_push_pull_cost_16093, glam_args)
            if _push_pull_condition_16094[]
                _push_pull_condition_16094 = glam_release!(_push_pull_condition_16094, glam_args)
                D_new = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_T_16089, 0), ))
                _short_circuit_16552 = Finch.ShortCircuitScalar{Inf, Float64}()
                (__G_T_16089_stored_16090, _D_new_prev_16099, _D_prev_16096, _G_T_16089, _G_stored_16091, D, D_new, G, ) = kernel_e5f51d947cf7412dbad1d5946032ba46(D, _G_T_16089, __G_T_16089_stored_16090, _D_new_prev_16099, _D_prev_16096, _G_stored_16091, G, D_new, _short_circuit_16552, finch_size(D, 0), finch_size(_G_T_16089, 0))
                _short_circuit_16552 = glam_release!(_short_circuit_16552, glam_args)
            else
                _push_pull_condition_16094 = glam_release!(_push_pull_condition_16094, glam_args)
                D_new = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 1), ))
                (__G_T_16089_stored_16090, _D_new_prev_16099, _D_prev_16096, _G_T_16089, _G_stored_16091, D, D_new, G, ) = kernel_5267cb9a125949148e4ac3eb80285b0d(D, G, __G_T_16089_stored_16090, _D_new_prev_16099, _D_prev_16096, _G_T_16089, _G_stored_16091, D_new, finch_size(D, 0), finch_size(G, 1))
            end
            _D_changed_16098 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _D_new_changed_16101 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _changed_16095 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_16089_stored_16090, _G_T_16089, _G_stored_16091, _changed_16095, D, D_new, G, ) = kernel_09aafd49f1544e9f846a270e576397b5(D, D_new, _D_prev_16096, _D_new_prev_16099, __G_T_16089_stored_16090, _G_T_16089, _G_stored_16091, G, _D_changed_16098, _D_new_changed_16101, _changed_16095, finch_size(D, 0), finch_size(D_new, 0))
            _D_changed_16098 = glam_release!(_D_changed_16098, glam_args)
            _D_new_changed_16101 = glam_release!(_D_new_changed_16101, glam_args)
            _D_new_prev_16099 = glam_release!(_D_new_prev_16099, glam_args)
            _D_prev_16096 = glam_release!(_D_prev_16096, glam_args)
        end
        _changed_16095 = glam_release!(_changed_16095, glam_args)
        __G_T_16089_stored_16090 = glam_release!(__G_T_16089_stored_16090, glam_args)
        _G_T_16089 = glam_release!(_G_T_16089, glam_args)
        _G_stored_16091 = glam_release!(_G_stored_16091, glam_args)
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
