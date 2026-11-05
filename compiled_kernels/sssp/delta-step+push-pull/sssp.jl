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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#20329 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#20329, G, source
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#20365 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#20366 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#20366, D, G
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#20331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20332 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#20343 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#20364 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#20364, #delta#20331, #start#20332, D, G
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
    Finch.@finch_kernel function kernel_e64aac2264814301ab68c48c1244ef4e(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #delta#20331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20332 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20344 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#20345 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20352 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#20344, #condition#20352, #delta#20331, #start#20332, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5c9bc2748fbb4dcea4c970a00da35c51(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: #start#20332 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#20344 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20367_stored#20368 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20367 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20369 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#20333 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#20346 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20367_stored#20368, #D_bucket#20333, #G_T#20367, #G_stored#20369, #bucket#20344, #condition#20351, #delta#20331, #hi#20348, #lo#20347, #start#20332, D, G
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
    Finch.@finch_kernel function kernel_99954bfc1d384597b2872629d295f0b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18)
        v8 .= 0.0
        v8[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v9 .= 0.0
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
# arguments: #D_bucket#20333 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20367 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20367_stored#20368 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20369 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20344 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20332 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket_prev#20334 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#20370 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20371 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20372 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20367_stored#20368, #D_bucket#20333, #D_bucket_prev#20334, #G_T#20367, #G_stored#20369, #bucket#20344, #delta#20331, #hi#20348, #lo#20347, #push_pull_condition#20372, #start#20332, D, G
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
    Finch.@finch_kernel function kernel_16dcc4bd7b0846e9b9dea426ed21d8dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= Inf
        for v22 = 1:v15
            v11[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= (max(finch_size(v1,0),1) * max(min(finch_size(v0,0),v2[]),1))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v3,0)),1) * max(v4[],1))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v2,v0,v11,v1,v4,v5,v6,v7,v8,v14,v9,v10,v3
    end
end)

# block kernel 6
# arguments: #D_bucket#20333 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20367 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20367_stored#20368 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#20334 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#20369 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20344 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20332 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20349 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#20567 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#20367_stored#20368, #D_bucket_prev#20334, #D_reached#20349, #G_T#20367, #G_stored#20369, #bucket#20344, #delta#20331, #hi#20348, #lo#20347, #start#20332, D, G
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
    Finch.@finch_kernel function kernel_59796ad141224c909bc5e8c8355b85ee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #D_bucket#20333 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20367_stored#20368 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#20334 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20367 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20369 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20344 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20332 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20349 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#20367_stored#20368, #D_bucket_prev#20334, #D_reached#20349, #G_T#20367, #G_stored#20369, #bucket#20344, #delta#20331, #hi#20348, #lo#20347, #start#20332, D, G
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
    Finch.@finch_kernel function kernel_c1aaa84888ed493ea17a977ea3222b6c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20349 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#20347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket_prev#20334 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20367_stored#20368 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20367 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20369 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20344 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20332 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#20333 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#20346 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20367_stored#20368, #D_bucket#20333, #G_T#20367, #G_stored#20369, #bucket#20344, #condition#20351, #delta#20331, #hi#20348, #lo#20347, #start#20332, D, G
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
    Finch.@finch_kernel function kernel_c8e6411385984cbe9be28e80896870ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22)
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
# arguments: #bucket#20344 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#20332 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#20331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20367_stored#20368 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20367 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20369 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#20345 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20352 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20367_stored#20368, #G_T#20367, #G_stored#20369, #bucket#20344, #condition#20352, #delta#20331, #start#20332, D, G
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
    Finch.@finch_kernel function kernel_b1eba40a73b74f429ee67e4f48076cd5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #delta#20331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#20332 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20337 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#20340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20353 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#20354 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20363 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#20340, #G_L#20337, #bucket#20353, #condition#20363, #delta#20331, #start#20332, D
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

# block kernel 11
# arguments: #start#20332 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#20353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#20340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20337 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20357 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#20333 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #count#20355 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20362 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#20333, #G_H#20340, #G_L#20337, #bucket#20353, #condition#20362, #delta#20331, #hi#20357, #lo#20356, #start#20332, D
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

# block kernel 12
# arguments: #D_bucket#20333 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#20337 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#20356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20357 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#20340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20332 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#20334 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#20358 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#20355 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20362 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#20333, #G_H#20340, #G_L#20337, #bucket#20353, #condition#20362, #delta#20331, #hi#20357, #lo#20356, #start#20332, D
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
    Finch.@finch_kernel function kernel_4fc5f501a3a24b0392e1c10bbebca981(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v19,v20)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#20356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20357 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#20340 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20353 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#20332 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#20331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#20337 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#20333 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#20360 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#20354 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20363 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#20340, #G_L#20337, #bucket#20353, #condition#20363, #delta#20331, #start#20332, D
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
    Finch.@finch_kernel function kernel_724d80402f434d5a857af79f9635d349(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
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
# arguments: ##G_T#20373_stored#20374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20373 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20375 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#20379 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20373_stored#20374, #G_T#20373, #G_stored#20375, #changed#20379, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cace98f62355491f8308218ab0a3603f(v0,v1,v2,v3,v4,v5)
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20373 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20373_stored#20374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20375 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#20380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#20376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20377 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20378 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20373_stored#20374, #D_prev#20380, #G_T#20373, #G_stored#20375, #push_pull_condition#20378, D, G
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
    Finch.@finch_kernel function kernel_af9fc36720ba4a9893a1a358595b9ebf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5 .= Inf
        for v15 = 1:v9
            v5[v15] <<Finch.initwrite(Inf)>>= v0[v15]
        end
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (max(finch_size(v1,0),1) * max(min(finch_size(v0,0),v2[]),1))
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v3,0)),1) * max(v4[],1))
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v6[] <= v7[])
        return v2,v5,v1,v4,v8,v0,v3
    end
end)

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20373 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20373_stored#20374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#20380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#20375 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#20830 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#20373_stored#20374, #D_prev#20380, #G_T#20373, #G_stored#20375, D, D_new, G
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
    Finch.@finch_kernel function kernel_40a88f9108784d3ca582b335a1e3ff79(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20373_stored#20374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#20380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20373 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20375 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#20373_stored#20374, #D_prev#20380, #G_T#20373, #G_stored#20375, D, D_new, G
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
    Finch.@finch_kernel function kernel_46a2b58bc3324c2fb15c11392ec3e7cf(v0,v1,v2,v3,v4,v5,v6,v7,v9)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20373_stored#20374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20373 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20375 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#20379 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#20373_stored#20374, #G_T#20373, #G_stored#20375, #changed#20379, D, G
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
    Finch.@finch_kernel function kernel_182c171d85944054a794d35d8fbcd213(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
    local _init_arg_20329, D, _ok_20365, _condition_20366, _delta_20331, _start_20332, _ok_20343, _condition_20364, _bucket_20344, _remaining_20345, _condition_20352, _G_T_20367, _G_stored_20369, __G_T_20367_stored_20368, _lo_20347, _hi_20348, _D_bucket_20333, _count_20346, _condition_20351, _D_bucket_prev_20334, _push_pull_cost_20370, _push_pull_cost_20371, _push_pull_condition_20372, _D_reached_20349, _short_circuit_20567, _G_L_20337, _G_H_20340, _bucket_20353, _remaining_20354, _condition_20363, _lo_20356, _hi_20357, _count_20355, _condition_20362, _D_reached_20358, _D_reached_heavy_20360, _G_T_20373, _G_stored_20375, __G_T_20373_stored_20374, _changed_20379, _D_prev_20380, _push_pull_cost_20376, _push_pull_cost_20377, _push_pull_condition_20378, D_new, _short_circuit_20830
    glam_args = (G, source, )
    _init_arg_20329 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_20329, G, source, ) = kernel_f712bec0009e4f94b21c5aa714e3641d(G, source, _init_arg_20329)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20329[]))), Int(_init_arg_20329[])))
    _init_arg_20329 = glam_release!(_init_arg_20329, glam_args)
    _ok_20365 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_20366 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_20366, D, G, ) = kernel_7823c55e2cd245db992e75ce906a563a(D, source, G, _ok_20365, _condition_20366, finch_size(G, 0), finch_size(G, 1))
    _ok_20365 = glam_release!(_ok_20365, glam_args)
    if _condition_20366[]
        _condition_20366 = glam_release!(_condition_20366, glam_args)
        _delta_20331 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_20332 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_20343 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_20364 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_20364, _delta_20331, _start_20332, D, G, ) = kernel_e64aac2264814301ab68c48c1244ef4e(D, G, _delta_20331, _start_20332, _ok_20343, _condition_20364, finch_size(D, 0), finch_size(G, 0), finch_size(G, 1))
        _ok_20343 = glam_release!(_ok_20343, glam_args)
        if _condition_20364[]
            _condition_20364 = glam_release!(_condition_20364, glam_args)
            _bucket_20344 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_20345 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_20352 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_20344, _condition_20352, _delta_20331, _start_20332, D, G, ) = kernel_5c9bc2748fbb4dcea4c970a00da35c51(_delta_20331, _start_20332, D, G, _bucket_20344, _remaining_20345, _condition_20352)
            _remaining_20345 = glam_release!(_remaining_20345, glam_args)
            _G_T_20367 = glam_transpose(G, (1, 0,))
            _G_stored_20369 = glam_dimension_size(G, 1)
            __G_T_20367_stored_20368 = glam_dimension_size(_G_T_20367, 1)
            while _condition_20352[]
                _condition_20352 = glam_release!(_condition_20352, glam_args)
                _lo_20347 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_20348 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_20333 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_20346 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_20351 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_20367_stored_20368, _D_bucket_20333, _G_T_20367, _G_stored_20369, _bucket_20344, _condition_20351, _delta_20331, _hi_20348, _lo_20347, _start_20332, D, G, ) = kernel_99954bfc1d384597b2872629d295f0b4(_start_20332, _bucket_20344, _delta_20331, D, __G_T_20367_stored_20368, _G_T_20367, _G_stored_20369, G, _lo_20347, _hi_20348, _D_bucket_20333, _count_20346, _condition_20351, finch_size(D, 0), finch_size(_D_bucket_20333, 0))
                _count_20346 = glam_release!(_count_20346, glam_args)
                while _condition_20351[]
                    _condition_20351 = glam_release!(_condition_20351, glam_args)
                    _D_bucket_prev_20334 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_20333, 0), ))
                    _push_pull_cost_20370 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_20371 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_20372 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_20367_stored_20368, _D_bucket_20333, _D_bucket_prev_20334, _G_T_20367, _G_stored_20369, _bucket_20344, _delta_20331, _hi_20348, _lo_20347, _push_pull_condition_20372, _start_20332, D, G, ) = kernel_16dcc4bd7b0846e9b9dea426ed21d8dd(_D_bucket_20333, _G_T_20367, __G_T_20367_stored_20368, G, _G_stored_20369, _bucket_20344, _delta_20331, _hi_20348, _lo_20347, _start_20332, D, _D_bucket_prev_20334, _push_pull_cost_20370, _push_pull_cost_20371, _push_pull_condition_20372, finch_size(_D_bucket_20333, 0))
                    _push_pull_cost_20370 = glam_release!(_push_pull_cost_20370, glam_args)
                    _push_pull_cost_20371 = glam_release!(_push_pull_cost_20371, glam_args)
                    if _push_pull_condition_20372[]
                        _push_pull_condition_20372 = glam_release!(_push_pull_condition_20372, glam_args)
                        _D_reached_20349 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_T_20367, 0), ))
                        _short_circuit_20567 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_20367_stored_20368, _D_bucket_prev_20334, _D_reached_20349, _G_T_20367, _G_stored_20369, _bucket_20344, _delta_20331, _hi_20348, _lo_20347, _start_20332, D, G, ) = kernel_59796ad141224c909bc5e8c8355b85ee(_D_bucket_20333, _G_T_20367, __G_T_20367_stored_20368, _D_bucket_prev_20334, _G_stored_20369, _bucket_20344, _delta_20331, _hi_20348, _lo_20347, _start_20332, D, G, _D_reached_20349, _short_circuit_20567, finch_size(_D_bucket_20333, 0), finch_size(_G_T_20367, 0))
                        _D_bucket_20333 = glam_release!(_D_bucket_20333, glam_args)
                        _short_circuit_20567 = glam_release!(_short_circuit_20567, glam_args)
                    else
                        _push_pull_condition_20372 = glam_release!(_push_pull_condition_20372, glam_args)
                        _D_reached_20349 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                        (__G_T_20367_stored_20368, _D_bucket_prev_20334, _D_reached_20349, _G_T_20367, _G_stored_20369, _bucket_20344, _delta_20331, _hi_20348, _lo_20347, _start_20332, D, G, ) = kernel_c1aaa84888ed493ea17a977ea3222b6c(_D_bucket_20333, G, __G_T_20367_stored_20368, _D_bucket_prev_20334, _G_T_20367, _G_stored_20369, _bucket_20344, _delta_20331, _hi_20348, _lo_20347, _start_20332, D, _D_reached_20349, finch_size(_D_bucket_20333, 0), finch_size(G, 1))
                        _D_bucket_20333 = glam_release!(_D_bucket_20333, glam_args)
                    end
                    _D_bucket_20333 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _count_20346 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_20351 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_20367_stored_20368, _D_bucket_20333, _G_T_20367, _G_stored_20369, _bucket_20344, _condition_20351, _delta_20331, _hi_20348, _lo_20347, _start_20332, D, G, ) = kernel_c8e6411385984cbe9be28e80896870ed(D, _D_reached_20349, _lo_20347, _hi_20348, _D_bucket_prev_20334, __G_T_20367_stored_20368, _G_T_20367, _G_stored_20369, _bucket_20344, _delta_20331, _start_20332, G, _D_bucket_20333, _count_20346, _condition_20351, finch_size(D, 0), finch_size(_D_reached_20349, 0), finch_size(_D_bucket_20333, 0))
                    _D_bucket_prev_20334 = glam_release!(_D_bucket_prev_20334, glam_args)
                    _D_reached_20349 = glam_release!(_D_reached_20349, glam_args)
                    _count_20346 = glam_release!(_count_20346, glam_args)
                end
                _condition_20351 = glam_release!(_condition_20351, glam_args)
                _remaining_20345 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_20352 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_20367_stored_20368, _G_T_20367, _G_stored_20369, _bucket_20344, _condition_20352, _delta_20331, _start_20332, D, G, ) = kernel_b1eba40a73b74f429ee67e4f48076cd5(_bucket_20344, D, _start_20332, _delta_20331, __G_T_20367_stored_20368, _G_T_20367, _G_stored_20369, G, _remaining_20345, _condition_20352, finch_size(D, 0))
                _D_bucket_20333 = glam_release!(_D_bucket_20333, glam_args)
                _hi_20348 = glam_release!(_hi_20348, glam_args)
                _lo_20347 = glam_release!(_lo_20347, glam_args)
                _remaining_20345 = glam_release!(_remaining_20345, glam_args)
            end
            _condition_20352 = glam_release!(_condition_20352, glam_args)
            __G_T_20367_stored_20368 = glam_release!(__G_T_20367_stored_20368, glam_args)
            _G_T_20367 = glam_release!(_G_T_20367, glam_args)
            _G_stored_20369 = glam_release!(_G_stored_20369, glam_args)
            _bucket_20344 = glam_release!(_bucket_20344, glam_args)
            _delta_20331 = glam_release!(_delta_20331, glam_args)
            _start_20332 = glam_release!(_start_20332, glam_args)
        else
            _condition_20364 = glam_release!(_condition_20364, glam_args)
            _G_L_20337 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_20340 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_20353 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_20354 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_20363 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_20340, _G_L_20337, _bucket_20353, _condition_20363, _delta_20331, _start_20332, D, ) = kernel_deea2accf15e4c16a50fe399c09397e2(_delta_20331, G, _start_20332, D, _G_L_20337, _G_H_20340, _bucket_20353, _remaining_20354, _condition_20363, finch_size(G, 0), finch_size(G, 1))
            _remaining_20354 = glam_release!(_remaining_20354, glam_args)
            while _condition_20363[]
                _condition_20363 = glam_release!(_condition_20363, glam_args)
                _lo_20356 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_20357 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_20333 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _count_20355 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_20362 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_20333, _G_H_20340, _G_L_20337, _bucket_20353, _condition_20362, _delta_20331, _hi_20357, _lo_20356, _start_20332, D, ) = kernel_c8fcb179d3814935985f7bb2a9e11a24(_start_20332, _bucket_20353, _delta_20331, D, _G_H_20340, _G_L_20337, _lo_20356, _hi_20357, _D_bucket_20333, _count_20355, _condition_20362, finch_size(D, 0), finch_size(_D_bucket_20333, 0))
                _count_20355 = glam_release!(_count_20355, glam_args)
                while _condition_20362[]
                    _condition_20362 = glam_release!(_condition_20362, glam_args)
                    _D_bucket_prev_20334 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_20333, 0), ))
                    _D_reached_20358 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_20333, 0), ))
                    _count_20355 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_20362 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_bucket_prev_20334, _D_bucket_20333 = _D_bucket_20333, _D_bucket_prev_20334
                    (_D_bucket_20333, _G_H_20340, _G_L_20337, _bucket_20353, _condition_20362, _delta_20331, _hi_20357, _lo_20356, _start_20332, D, ) = kernel_4fc5f501a3a24b0392e1c10bbebca981(_D_bucket_20333, _G_L_20337, D, _lo_20356, _hi_20357, _G_H_20340, _bucket_20353, _delta_20331, _start_20332, _D_bucket_prev_20334, _D_reached_20358, _count_20355, _condition_20362, finch_size(_D_bucket_20333, 0), finch_size(_G_L_20337, 1), finch_size(D, 0), finch_size(_D_bucket_prev_20334, 0), finch_size(_D_reached_20358, 0))
                    _D_bucket_prev_20334 = glam_release!(_D_bucket_prev_20334, glam_args)
                    _D_reached_20358 = glam_release!(_D_reached_20358, glam_args)
                    _count_20355 = glam_release!(_count_20355, glam_args)
                end
                _condition_20362 = glam_release!(_condition_20362, glam_args)
                _D_bucket_20333 = glam_release!(_D_bucket_20333, glam_args)
                _D_bucket_20333 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_heavy_20360 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _remaining_20354 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_20363 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_20340, _G_L_20337, _bucket_20353, _condition_20363, _delta_20331, _start_20332, D, ) = kernel_724d80402f434d5a857af79f9635d349(D, _lo_20356, _hi_20357, _G_H_20340, _bucket_20353, _start_20332, _delta_20331, _G_L_20337, _D_bucket_20333, _D_reached_heavy_20360, _remaining_20354, _condition_20363, finch_size(D, 0), finch_size(_G_H_20340, 1), finch_size(_D_bucket_20333, 0), finch_size(_D_reached_heavy_20360, 0))
                _D_bucket_20333 = glam_release!(_D_bucket_20333, glam_args)
                _D_reached_heavy_20360 = glam_release!(_D_reached_heavy_20360, glam_args)
                _hi_20357 = glam_release!(_hi_20357, glam_args)
                _lo_20356 = glam_release!(_lo_20356, glam_args)
                _remaining_20354 = glam_release!(_remaining_20354, glam_args)
            end
            _condition_20363 = glam_release!(_condition_20363, glam_args)
            _G_H_20340 = glam_release!(_G_H_20340, glam_args)
            _G_L_20337 = glam_release!(_G_L_20337, glam_args)
            _bucket_20353 = glam_release!(_bucket_20353, glam_args)
            _delta_20331 = glam_release!(_delta_20331, glam_args)
            _start_20332 = glam_release!(_start_20332, glam_args)
        end
    else
        _condition_20366 = glam_release!(_condition_20366, glam_args)
        _G_T_20373 = glam_transpose(G, (1, 0,))
        _G_stored_20375 = glam_dimension_size(G, 1)
        __G_T_20373_stored_20374 = glam_dimension_size(_G_T_20373, 1)
        _changed_20379 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_20373_stored_20374, _G_T_20373, _G_stored_20375, _changed_20379, D, G, ) = kernel_cace98f62355491f8308218ab0a3603f(__G_T_20373_stored_20374, _G_T_20373, _G_stored_20375, D, G, _changed_20379)
        while _changed_20379[]
            _changed_20379 = glam_release!(_changed_20379, glam_args)
            _D_prev_20380 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _push_pull_cost_20376 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_20377 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_20378 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_20373_stored_20374, _D_prev_20380, _G_T_20373, _G_stored_20375, _push_pull_condition_20378, D, G, ) = kernel_af9fc36720ba4a9893a1a358595b9ebf(D, _G_T_20373, __G_T_20373_stored_20374, G, _G_stored_20375, _D_prev_20380, _push_pull_cost_20376, _push_pull_cost_20377, _push_pull_condition_20378, finch_size(D, 0))
            _push_pull_cost_20376 = glam_release!(_push_pull_cost_20376, glam_args)
            _push_pull_cost_20377 = glam_release!(_push_pull_cost_20377, glam_args)
            if _push_pull_condition_20378[]
                _push_pull_condition_20378 = glam_release!(_push_pull_condition_20378, glam_args)
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_T_20373, 0), ))
                _short_circuit_20830 = Finch.ShortCircuitScalar{Inf, Float64}()
                (__G_T_20373_stored_20374, _D_prev_20380, _G_T_20373, _G_stored_20375, D, D_new, G, ) = kernel_40a88f9108784d3ca582b335a1e3ff79(D, _G_T_20373, __G_T_20373_stored_20374, _D_prev_20380, _G_stored_20375, G, D_new, _short_circuit_20830, finch_size(D, 0), finch_size(_G_T_20373, 0))
                _short_circuit_20830 = glam_release!(_short_circuit_20830, glam_args)
            else
                _push_pull_condition_20378 = glam_release!(_push_pull_condition_20378, glam_args)
                D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                (__G_T_20373_stored_20374, _D_prev_20380, _G_T_20373, _G_stored_20375, D, D_new, G, ) = kernel_46a2b58bc3324c2fb15c11392ec3e7cf(D, G, __G_T_20373_stored_20374, _D_prev_20380, _G_T_20373, _G_stored_20375, D_new, finch_size(D, 0), finch_size(G, 1))
            end
            _changed_20379 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_20373_stored_20374, _G_T_20373, _G_stored_20375, _changed_20379, D, G, ) = kernel_182c171d85944054a794d35d8fbcd213(D, D_new, _D_prev_20380, __G_T_20373_stored_20374, _G_T_20373, _G_stored_20375, G, _changed_20379, finch_size(D, 0), finch_size(D_new, 0))
            _D_prev_20380 = glam_release!(_D_prev_20380, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_20379 = glam_release!(_changed_20379, glam_args)
        __G_T_20373_stored_20374 = glam_release!(__G_T_20373_stored_20374, glam_args)
        _G_T_20373 = glam_release!(_G_T_20373, glam_args)
        _G_stored_20375 = glam_release!(_G_stored_20375, glam_args)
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
