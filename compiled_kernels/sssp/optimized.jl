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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#9054 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#9054, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_acb4104591594d7086d3537177175e97(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#9086 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#9087 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#9087, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_6b6a8bdc35ed49c6aadcc8c33a6002b4(v0,v1,v2,v3,v4,v6,v7)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #total#9060 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#9061 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#9070 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#9085 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#9085, #delta#9056, #start#9057, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_3e84e21575b247cf9cd0ac15087da5d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v2 .= 0.0
        for v11 = 1:v8
            for v12 = 1:v9
                v2[] += ifelse(!isequal(v0[v12,v11],Inf),abs(v0[v12,v11]),0.0)
            end
        end
        v3 .= 0
        for v13 = 1:v8
            for v14 = 1:v9
                v3[] += !isequal(v0[v14,v13],Inf)
            end
        end
        v4 .= 0.0
        v4[] <<Finch.initwrite(0.0)>>= ifelse((v2[] > 0),(v2[] / v3[]),1.0)
        v5 .= Inf
        for v15 = 1:v10
            v5[] <<min>>= v1[v15]
        end
        v6 .= true
        for v16 = 1:v8
            for v17 = 1:v9
                v6[] &= Finch.or(isequal(v0[v17,v16],Inf),!((v4[] <= v0[v17,v16])))
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v6[]
        return v7,v4,v5,v1,v0
    end
end)

# block kernel 3
# arguments: #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#9072 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9077 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#9071, #condition#9077, #delta#9056, #start#9057, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_45cca8c748074a50876fc64c3d2a707c(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9077 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#9118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#9118_staged#9323 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #G_T#9118, #bucket#9071, #condition#9077, #delta#9056, #start#9057, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_b570ef42055a42479a85f01e03c03c3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v13,v14)
        v7 .= Inf
        for v15 = 1:v8
            for v16 = 1:v9
                if !isequal(v0[v16,v15],Inf)
                    v7[v15,v16] <<Finch.initwrite(Inf)>>= v0[v16,v15]
                end
            end
        end
        v6 .= Inf
        for v17 = 1:v13
            for v18 = 1:v14
                if !isequal(v7[v18,v17],Inf)
                    v6[v18,v17] <<Finch.initwrite(Inf)>>= v7[v18,v17]
                end
            end
        end
        return v6,v1,v2,v3,v4,v5,v0
    end
end)

# block kernel 5
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#9118_stored#9120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#9121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9077 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#9099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9118_stored#9120, #G_T#9118, #G_nonfill#9099, #G_stored#9121, #bucket#9071, #condition#9077, #delta#9056, #start#9057, D, G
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
    Finch.@finch_kernel function kernel_25f6dfab9a734a5d9da117540e00ca1e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

# block kernel 6
# arguments: #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#9118_stored#9120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9125_stored#9128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#9099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#9074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#9073 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9076 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9118_stored#9120, ##G_T#9125_stored#9128, #D_frontier#9058, #G_T#9118, #G_nonfill#9099, #G_stored#9121, #bucket#9071, #condition#9076, #delta#9056, #hi#9075, #lo#9074, #start#9057, D, G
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
    Finch.@finch_kernel function kernel_cdf78004b8764ce8a30e542dffa3c23a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22)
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

# block kernel 7
# arguments: #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#9118_stored#9120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9125_stored#9128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#9099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_prev#9088 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#9058_prev#9088, ##G_T#9118_stored#9120, ##G_T#9125_stored#9128, #D_frontier#9058, #G_T#9118, #G_nonfill#9099, #G_stored#9121, #bucket#9071, #delta#9056, #hi#9075, #lo#9074, #start#9057, D, G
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
    Finch.@finch_kernel function kernel_6a3929e924c745e49a980586863b6a82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v23 = 1:v14
            if !isequal(v0[v23],Inf)
                v13[v23] <<Finch.initwrite(Inf)>>= v0[v23]
            end
        end
        return v13,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 8
# arguments: #G_T#9118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_stored#9119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9118_stored#9120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#9121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9088 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#9125_stored#9128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#9099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#9122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#9123 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#9124 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#9058_prev#9088, ##G_T#9118_stored#9120, ##G_T#9125_stored#9128, #D_frontier#9058, #G_T#9118, #G_nonfill#9099, #G_stored#9121, #bucket#9071, #delta#9056, #hi#9075, #lo#9074, #push_pull_condition#9124, #start#9057, D, G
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
    Finch.@finch_kernel function kernel_8868e6b3e7054a92982660e09180c8ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v15[] <= v16[])
        return v5,v2,v6,v7,v0,v8,v4,v9,v10,v11,v12,v17,v13,v14,v3
    end
end)

# block kernel 9
# arguments: #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#9118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_prev#9088 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#9118_stored#9120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9125_stored#9128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#9099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#9535 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#9058_prev#9088, ##G_T#9118_stored#9120, ##G_T#9125_stored#9128, #D_reached#9059, #G_T#9118, #G_nonfill#9099, #G_stored#9121, #bucket#9071, #delta#9056, #hi#9075, #lo#9074, #start#9057, D, G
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
    Finch.@finch_kernel function kernel_19f3086c54924c5bb954f94ba806fdcd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 10
# arguments: #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_prev#9088 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#9118_stored#9120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9125_stored#9128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#9099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#9058_prev#9088, ##G_T#9118_stored#9120, ##G_T#9125_stored#9128, #D_reached#9059, #G_T#9118, #G_nonfill#9099, #G_stored#9121, #bucket#9071, #delta#9056, #hi#9075, #lo#9074, #start#9057, D, G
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
    Finch.@finch_kernel function kernel_8cbd5be88d7c4d1c900e0ddf1259e70f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

# block kernel 11
# arguments: #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#9074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#9058_prev#9088 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#9118_stored#9120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9125_stored#9128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#9099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#9073 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9076 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#9058_prev#9088, ##G_T#9118_stored#9120, ##G_T#9125_stored#9128, #D_frontier#9058, #D_reached#9059, #G_T#9118, #G_nonfill#9099, #G_stored#9121, #bucket#9071, #condition#9076, #delta#9056, #hi#9075, #lo#9074, #start#9057, D, G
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
    Finch.@finch_kernel function kernel_9e80eac0412441648d765f1ce0655b48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v26)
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

# block kernel 12
# arguments: ##D_frontier#9058_prev#9088 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#9099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#9118_stored#9120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9125_stored#9128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#9118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#9121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#9089 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#9100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_frontier#9058_prev#9088, ##G_T#9118_stored#9120, ##G_T#9125_stored#9128, #D_frontier#9058, #D_reached#9059, #G_T#9118, #G_nonfill#9099, #G_stored#9121, #active_result#9100, #bucket#9071, #delta#9056, #hi#9075, #lo#9074, #start#9057, D, G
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
    Finch.@finch_kernel function kernel_2b5c4d2e06ac4888963aeb02fd2445f5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v27)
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

# block kernel 13
# arguments: ##active_result#9100_stored#9126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_stored#9127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9125_stored#9128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#9121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9088 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#9118_stored#9120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#9099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#9100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#9130 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#9131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#9132 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#9058_prev#9088, ##G_T#9118_stored#9120, ##G_T#9125_stored#9128, #D_frontier#9058, #D_reached#9059, #G_T#9118, #G_nonfill#9099, #G_stored#9121, #active_result#9100, #bucket#9071, #delta#9056, #hi#9075, #lo#9074, #push_pull_condition#9132, #start#9057, D, G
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
    Finch.@finch_kernel function kernel_394b18577c154dbead5eb2f699349b77(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v0[],v5[]),1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v6,v7,v3,v8,v9,v1,v10,v5,v11,v12,v13,v14,v15,v20,v16,v17,v4
    end
end)

# block kernel 14
# arguments: #active_result#9100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#9118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_prev#9088 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#9118_stored#9120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9125_stored#9128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#9099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#9059_new#9097 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#9772 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#9058_prev#9088, ##D_reached#9059_new#9097, ##G_T#9118_stored#9120, ##G_T#9125_stored#9128, #D_reached#9059, #G_T#9118, #G_nonfill#9099, #G_stored#9121, #active_result#9100, #bucket#9071, #delta#9056, #hi#9075, #lo#9074, #start#9057, D, G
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
    Finch.@finch_kernel function kernel_9cce87d32786477c830118936fffd16e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

# block kernel 15
# arguments: #active_result#9100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_prev#9088 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#9118_stored#9120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9125_stored#9128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#9118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#9099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_new#9097 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_frontier#9058_prev#9088, ##D_reached#9059_new#9097, ##G_T#9118_stored#9120, ##G_T#9125_stored#9128, #D_reached#9059, #G_T#9118, #G_nonfill#9099, #G_stored#9121, #active_result#9100, #bucket#9071, #delta#9056, #hi#9075, #lo#9074, #start#9057, D, G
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
    Finch.@finch_kernel function kernel_f7719727f8704ca4a2923831e6048c81(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

# block kernel 16
# arguments: #active_result#9100 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#9059_new#9097 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#9074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#9058_prev#9088 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#9118_stored#9120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9125_stored#9128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#9099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#9059_merged#9098 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#9073 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9076 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#9058_prev#9088, ##G_T#9118_stored#9120, ##G_T#9125_stored#9128, #D_frontier#9058, #D_reached#9059, #G_T#9118, #G_nonfill#9099, #G_stored#9121, #bucket#9071, #condition#9076, #delta#9056, #hi#9075, #lo#9074, #start#9057, D, G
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
    Finch.@finch_kernel function kernel_8ec8845aa12f41108bd6c5c63057f75e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v31,v32)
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

# block kernel 17
# arguments: #bucket#9071 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9118_stored#9120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9125_stored#9128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9118 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#9099 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#9072 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9077 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9118_stored#9120, ##G_T#9125_stored#9128, #G_T#9118, #G_nonfill#9099, #G_stored#9121, #bucket#9071, #condition#9077, #delta#9056, #start#9057, D, G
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
    Finch.@finch_kernel function kernel_a801fd89ed5b41d9b8c43169d4d50852(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 18
# arguments: #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#9079 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9084 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#9067, #G_L#9064, #bucket#9078, #condition#9084, #delta#9056, #start#9057, D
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
    Finch.@finch_kernel function kernel_ab5be5d5177a4b968c9f7f8789701a44(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 19
# arguments: #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#9080 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9083 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#9058, #G_H#9067, #G_L#9064, #bucket#9078, #condition#9083, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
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
    Finch.@finch_kernel function kernel_41ed15b26ed94332a87a745eb841baf7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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

# block kernel 20
# arguments: #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#9080 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9083 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#9058_prev#9090, #D_frontier#9058, #D_reached#9059, #G_H#9067, #G_L#9064, #bucket#9078, #condition#9083, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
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
        v13 = 1
        v15 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_a61071df2e0649fe8bc6fb719b80d6ce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v19,v20)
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
        return v9,v0,v10,v5,v1,v6,v12,v7,v3,v2,v8,v4
    end
end)

# block kernel 21
# arguments: #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9083 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_T#9133 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#9064_T#9133_staged#10033 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#9058_prev#9090, ##G_L#9064_T#9133, #D_frontier#9058, #D_reached#9059, #G_H#9067, #G_L#9064, #bucket#9078, #condition#9083, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_9a81846308e240e1835c4a69295071b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v24,v25)
        v13 .= Inf
        for v26 = 1:v14
            for v27 = 1:v15
                if !isequal(v0[v27,v26],Inf)
                    v13[v26,v27] <<Finch.initwrite(Inf)>>= v0[v27,v26]
                end
            end
        end
        v12 .= Inf
        for v28 = 1:v24
            for v29 = 1:v25
                if !isequal(v13[v29,v28],Inf)
                    v12[v29,v28] <<Finch.initwrite(Inf)>>= v13[v29,v28]
                end
            end
        end
        return v1,v12,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 22
# arguments: #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_T#9133 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_stored#9137 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9083 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_nonfill#9113 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#9058_prev#9090, ##G_L#9064_T#9133, ##G_L#9064_nonfill#9113, ##G_L#9064_stored#9137, #D_frontier#9058, #D_reached#9059, #G_H#9067, #G_L#9064, #bucket#9078, #condition#9083, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_5c9fd5499bc443449dbcbc7552b2dd3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v27 = 1:v15
            for v28 = 1:v16
                if !isequal(!isequal(v0[v28,v27],Inf),false)
                    v14[v28,v27] <<Finch.initwrite(false)>>= !isequal(v0[v28,v27],Inf)
                end
            end
        end
        return v1,v2,v14,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 23
# arguments: ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_nonfill#9113 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ###G_L#9064_T#9133_stored#9136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9133 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_stored#9137 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#9091 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#9114 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ###G_L#9064_T#9133_stored#9136, ##D_frontier#9058_prev#9090, ##G_L#9064_T#9133, ##G_L#9064_nonfill#9113, ##G_L#9064_stored#9137, #D_frontier#9058, #D_reached#9059, #G_H#9067, #G_L#9064, #active_result#9114, #bucket#9078, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v20 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_a25b5ebade84465ba3a89032902575e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20,v29)
        v15 .= false
        for v31 = 1:v17
            if !isequal(!isequal(v0[v31],v1[v31]),false)
                v15[v31] <<Finch.initwrite(false)>>= !isequal(v0[v31],v1[v31])
            end
        end
        for v32 = 1:v29
            if v15[v32]
                v0[v32] := v1[v32]
            end
        end
        v16 .= false
        for v33 = 1:v29
            if !isequal(v15[v33],false)
                for v34 = 1:v20
                    if !isequal(Finch.and(v15[v33],v2[v34,v33]),false)
                        v16[v34] |= Finch.and(v15[v33],v2[v34,v33])
                    end
                end
            end
        end
        return v3,v0,v4,v2,v5,v1,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 24
# arguments: ##active_result#9114_stored#9134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9133 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_stored#9135 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9133_stored#9136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_stored#9137 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_nonfill#9113 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#9114 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#9138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#9139 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#9140 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#9064_T#9133_stored#9136, ##D_frontier#9058_prev#9090, ##G_L#9064_T#9133, ##G_L#9064_nonfill#9113, ##G_L#9064_stored#9137, #D_frontier#9058, #D_reached#9059, #G_H#9067, #G_L#9064, #active_result#9114, #bucket#9078, #delta#9056, #hi#9082, #lo#9081, #push_pull_condition#9140, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_744bef6b110145cf9ae6e6de9d9b9cee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v19 .= 0.0
        v19[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v0[],v5[]),1))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= (v18[] <= v19[])
        return v3,v6,v1,v7,v5,v8,v9,v10,v4,v11,v12,v13,v14,v15,v20,v16,v17
    end
end)

# block kernel 25
# arguments: #active_result#9114 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_T#9133 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#9064_T#9133_stored#9136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_nonfill#9113 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9137 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_new#9111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#10229 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_L#9064_T#9133_stored#9136, ##D_frontier#9058_prev#9090, ##D_reached#9059_new#9111, ##G_L#9064_T#9133, ##G_L#9064_nonfill#9113, ##G_L#9064_stored#9137, #D_reached#9059, #G_H#9067, #G_L#9064, #active_result#9114, #bucket#9078, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_bb1361364beb4688ba6e963e1194c3c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= Inf
        for v32 = 1:v18
            if !isequal(v0[v32],false)
                v17 .= Inf
                for v33 = 1:v19
                    v17[] <<min>>= (ifelse(v0[v32],0,Inf) + v1[Finch.follow(v33)] + v2[v33,v32])
                end
                if !isequal(v17[],Inf)
                    v16[v32] <<min>>= v17[]
                end
            end
        end
        return v3,v4,v16,v2,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 26
# arguments: #active_result#9114 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#9064_T#9133_stored#9136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_T#9133 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_nonfill#9113 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9137 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_new#9111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_L#9064_T#9133_stored#9136, ##D_frontier#9058_prev#9090, ##D_reached#9059_new#9111, ##G_L#9064_T#9133, ##G_L#9064_nonfill#9113, ##G_L#9064_stored#9137, #D_reached#9059, #G_H#9067, #G_L#9064, #active_result#9114, #bucket#9078, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_fc78763d1588482fb6f7f50fd483e005(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v31 = 1:v18
            if !isequal(v1[v31],Inf)
                for v32 = 1:v17
                    if !isequal((ifelse(v0[Finch.follow(v32)],0,Inf) + v1[v31] + v2[v32,v31]),Inf)
                        v16[v32] <<min>>= (ifelse(v0[Finch.follow(v32)],0,Inf) + v1[v31] + v2[v32,v31])
                    end
                end
            end
        end
        return v3,v4,v16,v5,v6,v7,v8,v9,v2,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 27
# arguments: #active_result#9114 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#9059_new#9111 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###G_L#9064_T#9133_stored#9136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_T#9133 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_nonfill#9113 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9137 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#9059_merged#9112 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#9080 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9083 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#9064_T#9133_stored#9136, ##D_frontier#9058_prev#9090, ##G_L#9064_T#9133, ##G_L#9064_nonfill#9113, ##G_L#9064_stored#9137, #D_frontier#9058, #D_reached#9059, #G_H#9067, #G_L#9064, #bucket#9078, #condition#9083, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v33 = 1
        v34 = 1
    Finch.@finch_kernel function kernel_0a1706eff26642b3a64e5b53bb043bcd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v33,v34)
        v16 .= Inf
        for v35 = 1:v20
            if !isequal(ifelse(v0[v35],v1[v35],v2[v35]),Inf)
                v16[v35] <<Finch.initwrite(Inf)>>= ifelse(v0[v35],v1[v35],v2[v35])
            end
        end
        v17 .= Inf
        for v36 = 1:v33
            if !isequal(ifelse(Finch.and(Finch.and((v16[v36] >= v3[]),(v16[v36] < v4[])),!isequal(min(v16[v36],v5[v36]),v5[v36])),v16[v36],Inf),Inf)
                v17[v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v16[v36] >= v3[]),(v16[v36] < v4[])),!isequal(min(v16[v36],v5[v36]),v5[v36])),v16[v36],Inf)
            end
        end
        for v37 = 1:v33
            v5[v37] <<min>>= v16[v37]
        end
        v18 .= 0
        for v38 = 1:v34
            v18[] += !isequal(v17[v38],Inf)
        end
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v18[] > 0)
        return v6,v7,v8,v9,v10,v17,v16,v11,v12,v13,v19,v14,v4,v3,v15,v5
    end
end)

# block kernel 28
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#9079 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9084 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, #G_H#9067, #G_L#9064, #bucket#9078, #condition#9084, #delta#9056, #start#9057, D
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
    Finch.@finch_kernel function kernel_a2cc6ab95c9447268687c218402ab977(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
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
        return v8,v9,v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 29
# arguments: #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9084 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#9064_T#9141_staged#10391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_L#9064_T#9141, #G_H#9067, #G_L#9064, #bucket#9078, #condition#9084, #delta#9056, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_544a42f131574412b33c95f4fdfa92fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v20,v21)
        v10 .= Inf
        for v22 = 1:v11
            for v23 = 1:v12
                if !isequal(v0[v23,v22],Inf)
                    v10[v22,v23] <<Finch.initwrite(Inf)>>= v0[v23,v22]
                end
            end
        end
        v9 .= Inf
        for v24 = 1:v20
            for v25 = 1:v21
                if !isequal(v10[v25,v24],Inf)
                    v9[v25,v24] <<Finch.initwrite(Inf)>>= v10[v25,v24]
                end
            end
        end
        return v1,v2,v9,v3,v0,v4,v5,v6,v7,v8
    end
end)

# block kernel 30
# arguments: #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9084 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#9067_T#9156_staged#10429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_L#9064_T#9141, ##G_L#9064_stored#9144, #G_H#9067, #G_L#9064, #bucket#9078, #condition#9084, #delta#9056, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_42b235135a634edeb90db29a60fa2f41(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v24,v25)
        v12 .= Inf
        for v26 = 1:v13
            for v27 = 1:v14
                if !isequal(v0[v27,v26],Inf)
                    v12[v26,v27] <<Finch.initwrite(Inf)>>= v0[v27,v26]
                end
            end
        end
        v11 .= Inf
        for v28 = 1:v24
            for v29 = 1:v25
                if !isequal(v12[v29,v28],Inf)
                    v11[v29,v28] <<Finch.initwrite(Inf)>>= v12[v29,v28]
                end
            end
        end
        return v1,v2,v11,v3,v4,v0,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 31
# arguments: #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9084 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ###G_L#9064_T#9141_stored#9143, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_stored#9144, #G_H#9067, #G_L#9064, #bucket#9078, #condition#9084, #delta#9056, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_c95166c6f5b941d5926e79c330563722(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v28 = 1:v15
            for v29 = 1:v16
                if !isequal(!isequal(v0[v29,v28],Inf),false)
                    v14[v29,v28] <<Finch.initwrite(false)>>= !isequal(v0[v29,v28],Inf)
                end
            end
        end
        return v1,v2,v3,v4,v14,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 32
# arguments: #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9084 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #G_H#9067, #G_L#9064, #bucket#9078, #condition#9084, #delta#9056, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_48dfbdaea2d54b7bb8de03972892e513(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v32 = 1:v17
            for v33 = 1:v18
                if !isequal(!isequal(v0[v33,v32],Inf),false)
                    v16[v33,v32] <<Finch.initwrite(false)>>= !isequal(v0[v33,v32],Inf)
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v0,v11,v12,v13,v14,v15
    end
end)

# block kernel 33
# arguments: #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#9080 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9083 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #D_frontier#9058, #G_H#9067, #G_L#9064, #bucket#9078, #condition#9083, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_7238228e45474759b4b373a6f611d938(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v37)
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v19 .= Inf
        for v38 = 1:v22
            if !isequal(ifelse(Finch.and((v3[v38] >= v17[]),(v3[v38] < v18[])),v3[v38],Inf),Inf)
                v19[v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v38] >= v17[]),(v3[v38] < v18[])),v3[v38],Inf)
            end
        end
        v20 .= 0
        for v39 = 1:v37
            v20[] += !isequal(v19[v39],Inf)
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v19,v15,v16,v1,v21,v2,v18,v17,v0,v3
    end
end)

# block kernel 34
# arguments: #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9090, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #D_frontier#9058, #G_H#9067, #G_L#9064, #bucket#9078, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_fb22849e21bb482ebf2aed97aff45569(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= Inf
        for v38 = 1:v21
            if !isequal(v0[v38],Inf)
                v20[v38] <<Finch.initwrite(Inf)>>= v0[v38]
            end
        end
        return v1,v2,v3,v20,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 35
# arguments: ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_stored#9142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#9145 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#9146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#9147 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9090, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #D_frontier#9058, #G_H#9067, #G_L#9064, #bucket#9078, #delta#9056, #hi#9082, #lo#9081, #push_pull_condition#9147, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f82f840118c442debc98f37d87c925d8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v23 .= 0.0
        v23[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= (v22[] <= v23[])
        return v5,v2,v6,v7,v8,v9,v10,v11,v12,v0,v13,v4,v14,v15,v3,v16,v17,v18,v19,v24,v20,v21
    end
end)

# block kernel 36
# arguments: #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#10825 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9090, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #D_reached#9059, #G_H#9067, #G_L#9064, #bucket#9078, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.ShortCircuitScalar{Inf, Float64}()
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_2ae3bb1835b04d55b78c78b9b17f540d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= Inf
        for v41 = 1:v24
            v22 .= Inf
            for v42 = 1:v23
                v22[] <<min>>= (v0[Finch.follow(v42)] + v1[v42,v41])
            end
            if !isequal(v22[],Inf)
                v21[v41] <<min>>= v22[]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v11,v12,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 37
# arguments: #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9090, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #D_reached#9059, #G_H#9067, #G_L#9064, #bucket#9078, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_6eac5d8d39e544be8406f3ecdf9205d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v21 .= Inf
        for v40 = 1:v22
            if !isequal(v0[v40],Inf)
                for v41 = 1:v24
                    if !isequal((v0[v40] + v1[v41,v40]),Inf)
                        v21[v41] <<min>>= (v0[v40] + v1[v41,v40])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v21,v14,v1,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 38
# arguments: #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#9080 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9083 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9090, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #D_frontier#9058, #D_reached#9059, #G_H#9067, #G_L#9064, #bucket#9078, #condition#9083, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_d12f3b98e6db497e97906eea8e10e3d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v41)
        v21 .= Inf
        for v42 = 1:v24
            if !isequal(ifelse(Finch.and(Finch.and((v0[v42] >= v1[]),(v0[v42] < v2[])),!isequal(min(v0[v42],v3[v42]),v3[v42])),v0[v42],Inf),Inf)
                v21[v42] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v42] >= v1[]),(v0[v42] < v2[])),!isequal(min(v0[v42],v3[v42]),v3[v42])),v0[v42],Inf)
            end
        end
        for v43 = 1:v24
            v3[v43] <<min>>= v0[v43]
        end
        v22 .= 0
        for v44 = 1:v41
            v22[] += !isequal(v21[v44],Inf)
        end
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v22[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21,v0,v16,v17,v18,v23,v19,v2,v1,v20,v3
    end
end)

# block kernel 39
# arguments: ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#9091 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#9105 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9090, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #D_frontier#9058, #D_reached#9059, #G_H#9067, #G_L#9064, #active_result#9105, #bucket#9078, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v22 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = 1
        v27 = 1
        v42 = 1
    Finch.@finch_kernel function kernel_3d4f66cf814f4d0a95430a047c56d83a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v27,v42)
        v22 .= false
        for v44 = 1:v24
            if !isequal(!isequal(v0[v44],v1[v44]),false)
                v22[v44] <<Finch.initwrite(false)>>= !isequal(v0[v44],v1[v44])
            end
        end
        for v45 = 1:v42
            if v22[v45]
                v0[v45] := v1[v45]
            end
        end
        v23 .= false
        for v46 = 1:v42
            if !isequal(v22[v46],false)
                for v47 = 1:v27
                    if !isequal(Finch.and(v22[v46],v2[v47,v46]),false)
                        v23[v47] |= Finch.and(v22[v46],v2[v47,v46])
                    end
                end
            end
        end
        return v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v2,v12,v1,v13,v14,v15,v23,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 40
# arguments: ##active_result#9105_stored#9149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_stored#9150 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#9105 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#9153 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#9154 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#9155 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9090, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #D_frontier#9058, #D_reached#9059, #G_H#9067, #G_L#9064, #active_result#9105, #bucket#9078, #delta#9056, #hi#9082, #lo#9081, #push_pull_condition#9155, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cae75b95e7c9463188b1ea0ff1e1ac3a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v25 .= 0.0
        v25[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v26 .= 0.0
        v26[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v0[],v5[]),1))
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= (v25[] <= v26[])
        return v6,v7,v3,v8,v9,v10,v11,v12,v13,v1,v14,v5,v15,v16,v17,v4,v18,v19,v20,v21,v22,v27,v23,v24
    end
end)

# block kernel 41
# arguments: #active_result#9105 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_new#9102 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#11172 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9090, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##D_reached#9059_new#9102, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #D_reached#9059, #G_H#9067, #G_L#9064, #active_result#9105, #bucket#9078, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.ShortCircuitScalar{Inf, Float64}()
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_3c3baaad574f46f4a0a5cee87d82a037(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v23 .= Inf
        for v45 = 1:v25
            if !isequal(v0[v45],false)
                v24 .= Inf
                for v46 = 1:v26
                    v24[] <<min>>= (ifelse(v0[v45],0,Inf) + v1[Finch.follow(v46)] + v2[v46,v45])
                end
                if !isequal(v24[],Inf)
                    v23[v45] <<min>>= v24[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v23,v9,v10,v11,v2,v12,v13,v14,v15,v16,v0,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 42
# arguments: #active_result#9105 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_new#9102 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9090, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##D_reached#9059_new#9102, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #D_reached#9059, #G_H#9067, #G_L#9064, #active_result#9105, #bucket#9078, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_8fbccb8fd27c4905b888ab3bc5307b03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v23 .= Inf
        for v44 = 1:v25
            if !isequal(v1[v44],Inf)
                for v45 = 1:v24
                    if !isequal((ifelse(v0[Finch.follow(v45)],0,Inf) + v1[v44] + v2[v45,v44]),Inf)
                        v23[v45] <<min>>= (ifelse(v0[Finch.follow(v45)],0,Inf) + v1[v44] + v2[v45,v44])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v23,v9,v10,v11,v12,v13,v14,v15,v16,v2,v0,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 43
# arguments: #active_result#9105 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#9059_new#9102 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#9059 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9090 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_reached#9059_merged#9103 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #count#9080 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9083 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9090, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #D_frontier#9058, #D_reached#9059, #G_H#9067, #G_L#9064, #bucket#9078, #condition#9083, #delta#9056, #hi#9082, #lo#9081, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = 1
        v46 = 1
        v47 = 1
    Finch.@finch_kernel function kernel_86bf70fe0d644642913022174c05dd34(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v46,v47)
        v23 .= Inf
        for v48 = 1:v27
            if !isequal(ifelse(v0[v48],v1[v48],v2[v48]),Inf)
                v23[v48] <<Finch.initwrite(Inf)>>= ifelse(v0[v48],v1[v48],v2[v48])
            end
        end
        v24 .= Inf
        for v49 = 1:v46
            if !isequal(ifelse(Finch.and(Finch.and((v23[v49] >= v3[]),(v23[v49] < v4[])),!isequal(min(v23[v49],v5[v49]),v5[v49])),v23[v49],Inf),Inf)
                v24[v49] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v23[v49] >= v3[]),(v23[v49] < v4[])),!isequal(min(v23[v49],v5[v49]),v5[v49])),v23[v49],Inf)
            end
        end
        for v50 = 1:v46
            v5[v50] <<min>>= v23[v50]
        end
        v25 .= 0
        for v51 = 1:v47
            v25[] += !isequal(v24[v51],Inf)
        end
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= (v25[] > 0)
        return v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v24,v23,v18,v19,v20,v26,v21,v4,v3,v22,v5
    end
end)

# block kernel 44
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#9081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#9082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#9093 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#9110 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #D_frontier#9058, #G_H#9067, #G_L#9064, #active_result#9110, #bucket#9078, #delta#9056, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v23 = 1
        v25 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_18aa254e8bd24ed1bac0347fc0bd58a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v38)
        v19 .= Inf
        for v40 = 1:v22
            if !isequal(ifelse(Finch.and((v0[v40] >= v1[]),(v0[v40] < v2[])),v0[v40],Inf),Inf)
                v19[v40] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v40] >= v1[]),(v0[v40] < v2[])),v0[v40],Inf)
            end
        end
        v20 .= false
        for v41 = 1:v23
            if !isequal(!isequal(v3[v41],v19[v41]),false)
                v20[v41] <<Finch.initwrite(false)>>= !isequal(v3[v41],v19[v41])
            end
        end
        for v42 = 1:v38
            if v20[v42]
                v3[v42] := v19[v42]
            end
        end
        v21 .= false
        for v43 = 1:v38
            if !isequal(v20[v43],false)
                for v44 = 1:v25
                    if !isequal(Finch.and(v20[v43],v4[v44,v43]),false)
                        v21[v44] |= Finch.and(v20[v43],v4[v44,v43])
                    end
                end
            end
        end
        return v5,v6,v7,v3,v8,v9,v4,v10,v11,v12,v13,v19,v14,v15,v21,v16,v17,v18,v0
    end
end)

# block kernel 45
# arguments: ##active_result#9110_stored#9157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#9058_stored#9158 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active_result#9110 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#9161 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#9162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#9163 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #D_frontier#9058, #G_H#9067, #G_L#9064, #active_result#9110, #bucket#9078, #delta#9056, #push_pull_condition#9163, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b283038c35514b0e94671b7939cdf9c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (max(min(v2[],finch_size(v4,0)),1) * max(min(v0[],v5[]),1))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v3,v6,v7,v8,v9,v1,v10,v5,v11,v12,v13,v14,v4,v15,v16,v17,v18,v23,v19,v20
    end
end)

# block kernel 46
# arguments: #active_result#9110 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_new#9107 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #short_circuit#11459 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##D_reached#9059_new#9107, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #G_H#9067, #G_L#9064, #active_result#9110, #bucket#9078, #delta#9056, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.ShortCircuitScalar{Inf, Float64}()
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_1bd5ded9fa2b45d5b008416fa661fc62(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= Inf
        for v39 = 1:v21
            if !isequal(v0[v39],false)
                v20 .= Inf
                for v40 = 1:v22
                    v20[] <<min>>= (ifelse(v0[v39],0,Inf) + v1[Finch.follow(v40)] + v2[v40,v39])
                end
                if !isequal(v20[],Inf)
                    v19[v39] <<min>>= v20[]
                end
            end
        end
        return v3,v4,v5,v6,v7,v19,v2,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18
    end
end)

# block kernel 47
# arguments: #active_result#9110 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_frontier#9058 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_new#9107 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##D_reached#9059_new#9107, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #G_H#9067, #G_L#9064, #active_result#9110, #bucket#9078, #delta#9056, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_9af5e76d10e24575b83eaf30cdfe4ec5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= Inf
        for v38 = 1:v21
            if !isequal(v1[v38],Inf)
                for v39 = 1:v20
                    if !isequal((ifelse(v0[Finch.follow(v39)],0,Inf) + v1[v38] + v2[v39,v38]),Inf)
                        v19[v39] <<min>>= (ifelse(v0[Finch.follow(v39)],0,Inf) + v1[v38] + v2[v39,v38])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v19,v8,v9,v10,v11,v12,v13,v2,v14,v0,v15,v16,v17,v18
    end
end)

# block kernel 48
# arguments: #active_result#9110 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#9059_new#9107 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#9059_last#9094 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#9078 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#9057 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#9056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_H#9067_T#9156_stored#9159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9141_stored#9143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#9064_T#9148_stored#9151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#9058_prev#9092 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_H#9067_T#9156 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_H#9067_nonfill#9109 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_H#9067_stored#9160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#9064_T#9141 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#9064_nonfill#9104 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#9064_stored#9144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#9067 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#9064 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#9059_merged#9108 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#9079 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#9084 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_H#9067_T#9156_stored#9159, ###G_L#9064_T#9141_stored#9143, ###G_L#9064_T#9148_stored#9151, ##D_frontier#9058_prev#9092, ##D_reached#9059_last#9094, ##G_H#9067_T#9156, ##G_H#9067_nonfill#9109, ##G_H#9067_stored#9160, ##G_L#9064_T#9141, ##G_L#9064_nonfill#9104, ##G_L#9064_stored#9144, #G_H#9067, #G_L#9064, #bucket#9078, #condition#9084, #delta#9056, #start#9057, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v25 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_f97b8f8cb4f54a57af7e2ba8edf98dea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v25,v39)
        v19 .= Inf
        for v40 = 1:v22
            if !isequal(ifelse(v0[v40],v1[v40],v2[v40]),Inf)
                v19[v40] <<Finch.initwrite(Inf)>>= ifelse(v0[v40],v1[v40],v2[v40])
            end
        end
        for v41 = 1:v39
            v3[v41] <<min>>= v19[v41]
        end
        v4[] += 1
        v20 .= 0
        for v42 = 1:v25
            v20[] += Finch.and((v3[v42] >= (v5[] + (v4[] * v6[]))),!isequal(v3[v42],Inf))
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > 0)
        return v7,v8,v9,v10,v19,v11,v12,v13,v14,v15,v16,v17,v18,v4,v21,v6,v5,v3
    end
end)

# block kernel 49
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#9196 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#9196, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f009f3d5026848b799ffc4c7373e579c(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 50
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#9095 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#9095, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
        v6 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_2612781e45354d98b5014760dbd4c91a(v0,v1,v2,v3,v4,v6,v8)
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

# block kernel 51
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#9095 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#9164 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#9164_staged#11664 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#9095, #G_T#9164, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_303d6be3b511478e8119d62d77eb6c3d(v0,v1,v2,v3,v4,v5,v6,v7,v13,v14)
        v5 .= Inf
        for v15 = 1:v6
            for v16 = 1:v7
                if !isequal(v0[v16,v15],Inf)
                    v5[v15,v16] <<Finch.initwrite(Inf)>>= v0[v16,v15]
                end
            end
        end
        v4 .= Inf
        for v17 = 1:v13
            for v18 = 1:v14
                if !isequal(v5[v18,v17],Inf)
                    v4[v18,v17] <<Finch.initwrite(Inf)>>= v5[v18,v17]
                end
            end
        end
        return v1,v4,v2,v3,v0
    end
end)

# block kernel 52
# arguments: ##G_T#9164_stored#9166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#9095 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#9164 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#9167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#9186 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9164_stored#9166, #D_prev#9095, #G_T#9164, #G_stored#9167, #changed#9186, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_daf6bc06431940a4b8b9a2ac14b4c886(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v7,v4,v5,v6
    end
end)

# block kernel 53
# arguments: #D_prev#9095 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#9164_stored#9166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9164 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#9167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#9095_prev#9187 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#9193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#9096 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#9095_prev#9187, ##G_T#9164_stored#9166, #D_new_prev#9193, #D_prev#9095, #G_T#9164, #G_stored#9167, #active#9096, D, G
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
    Finch.@finch_kernel function kernel_5a531f0bcc074708b8c4d3d520335ae9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v19)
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

# block kernel 54
# arguments: #G_T#9164 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#9096_stored#9165 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9164_stored#9166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#9167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#9095_prev#9187 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#9193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9095 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#9096 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#9168 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#9169 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#9170 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#9095_prev#9187, ##G_T#9164_stored#9166, #D_new_prev#9193, #D_prev#9095, #G_T#9164, #G_stored#9167, #active#9096, #push_pull_condition#9170, D, G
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
    Finch.@finch_kernel function kernel_92ceb9d9e53540a5abdd872374c9b746(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v10[] <= v11[])
        return v5,v2,v6,v7,v0,v4,v8,v12,v9,v3
    end
end)

# block kernel 55
# arguments: #active#9096 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#9164 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#9095_prev#9187 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#9164_stored#9166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#9193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9095 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#9167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#11782 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#9095_prev#9187, ##G_T#9164_stored#9166, #D_new_prev#9193, #D_prev#9095, #G_T#9164, #G_stored#9167, D, D_new, G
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
    Finch.@finch_kernel function kernel_4a0301d1528f4702950e04e1991f9759(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 56
# arguments: #active#9096 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#9095_prev#9187 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#9164_stored#9166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#9193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9095 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#9164 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#9167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#9095_prev#9187, ##G_T#9164_stored#9166, #D_new_prev#9193, #D_prev#9095, #G_T#9164, #G_stored#9167, D, D_new, G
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
    Finch.@finch_kernel function kernel_dafea75657df487b8ed71295db828373(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

# block kernel 57
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#9095 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#9095_prev#9187 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#9193 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#9164_stored#9166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9164 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#9167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#9095_changed#9189 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#9192 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#9195 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#9186 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9164_stored#9166, #D_prev#9095, #G_T#9164, #G_stored#9167, #changed#9186, D, D_new, G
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
    Finch.@finch_kernel function kernel_8eadbdad05464796bfd46fd889399c3a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
glam_alloc_6(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1, 1)))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))
glam_alloc_9(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1)))
glam_alloc_10(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_10 = glam_pool(typeof(glam_alloc_10(1)))
glam_alloc_11(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_11 = glam_pool(typeof(glam_alloc_11(1)))

function sssp(G, source)
    local _init_arg_9054, D, _ok_9086, _condition_9087, _total_9060, _count_9061, _delta_9056, _start_9057, _ok_9070, _condition_9085, _bucket_9071, _remaining_9072, _condition_9077, __G_T_9118_found_9171, _G_T_9118, __G_T_9118_staged_9323, _G_stored_9121, __G_T_9118_stored_9120, _G_nonfill_9099, __G_T_9125_stored_9128, _lo_9074, _hi_9075, _D_frontier_9058, _count_9073, _condition_9076, __D_frontier_9058_prev_9088, __D_frontier_9058_stored_9119, _push_pull_cost_9122, _push_pull_cost_9123, _push_pull_condition_9124, _D_reached_9059, _short_circuit_9535, _active_9089, _active_result_9100, __active_result_9100_stored_9126, __D_frontier_9058_stored_9127, _push_pull_cost_9130, _push_pull_cost_9131, _push_pull_condition_9132, __D_reached_9059_new_9097, _short_circuit_9772, __D_reached_9059_merged_9098, _G_L_9064, _G_H_9067, _bucket_9078, _remaining_9079, _condition_9084, _lo_9081, _hi_9082, _count_9080, _condition_9083, __D_frontier_9058_prev_9090, ___G_L_9064_T_9133_found_9174, __G_L_9064_T_9133, ___G_L_9064_T_9133_staged_10033, __G_L_9064_stored_9137, __G_L_9064_nonfill_9113, ___G_L_9064_T_9133_stored_9136, _active_9091, _active_result_9114, __active_result_9114_stored_9134, __D_frontier_9058_stored_9135, _push_pull_cost_9138, _push_pull_cost_9139, _push_pull_condition_9140, __D_reached_9059_new_9111, _short_circuit_10229, __D_reached_9059_merged_9112, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, ___G_L_9064_T_9141_found_9177, __G_L_9064_T_9141, ___G_L_9064_T_9141_staged_10391, __G_L_9064_stored_9144, ___G_H_9067_T_9156_found_9180, __G_H_9067_T_9156, ___G_H_9067_T_9156_staged_10429, __G_H_9067_stored_9160, ___G_L_9064_T_9141_stored_9143, __G_H_9067_nonfill_9109, ___G_H_9067_T_9156_stored_9159, __G_L_9064_nonfill_9104, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_stored_9142, _push_pull_cost_9145, _push_pull_cost_9146, _push_pull_condition_9147, _short_circuit_10825, _active_result_9105, __active_result_9105_stored_9149, __D_frontier_9058_stored_9150, _push_pull_cost_9153, _push_pull_cost_9154, _push_pull_condition_9155, __D_reached_9059_new_9102, _short_circuit_11172, __D_reached_9059_merged_9103, _active_9093, _active_result_9110, __active_result_9110_stored_9157, __D_frontier_9058_stored_9158, _push_pull_cost_9161, _push_pull_cost_9162, _push_pull_condition_9163, __D_reached_9059_new_9107, _short_circuit_11459, __D_reached_9059_merged_9108, _changed_9196, _D_prev_9095, D_new, __G_T_9164_found_9183, _G_T_9164, __G_T_9164_staged_11664, _G_stored_9167, __G_T_9164_stored_9166, _changed_9186, __D_prev_9095_prev_9187, _D_new_prev_9193, _active_9096, __active_9096_stored_9165, _push_pull_cost_9168, _push_pull_cost_9169, _push_pull_condition_9170, _short_circuit_11782, __D_prev_9095_changed_9189, _D_changed_9192, _D_new_changed_9195
    glam_args = (G, source, )
    _init_arg_9054 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_9054, G, source, ) = kernel_acb4104591594d7086d3537177175e97(G, source, _init_arg_9054)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_9054[]))), Int(_init_arg_9054[])))
    _init_arg_9054 = glam_release!(_init_arg_9054, glam_args)
    _ok_9086 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_9087 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_9087, D, G, ) = kernel_6b6a8bdc35ed49c6aadcc8c33a6002b4(D, source, G, _ok_9086, _condition_9087, finch_size(G, 0), finch_size(G, 1))
    _ok_9086 = glam_release!(_ok_9086, glam_args)
    if _condition_9087[]
        _condition_9087 = glam_release!(_condition_9087, glam_args)
        _total_9060 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_9061 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _delta_9056 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_9057 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_9070 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_9085 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_9085, _delta_9056, _start_9057, D, G, ) = kernel_3e84e21575b247cf9cd0ac15087da5d3(G, D, _total_9060, _count_9061, _delta_9056, _start_9057, _ok_9070, _condition_9085, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0))
        _count_9061 = glam_release!(_count_9061, glam_args)
        _ok_9070 = glam_release!(_ok_9070, glam_args)
        _total_9060 = glam_release!(_total_9060, glam_args)
        if _condition_9085[]
            _condition_9085 = glam_release!(_condition_9085, glam_args)
            _bucket_9071 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_9072 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_9077 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_9071, _condition_9077, _delta_9056, _start_9057, D, G, ) = kernel_45cca8c748074a50876fc64c3d2a707c(_delta_9056, _start_9057, D, G, _bucket_9071, _remaining_9072, _condition_9077)
            _remaining_9072 = glam_release!(_remaining_9072, glam_args)
            __G_T_9118_found_9171 = glam_has_transpose(G, (1, 0,))
            if __G_T_9118_found_9171[]
                __G_T_9118_found_9171 = glam_release!(__G_T_9118_found_9171, glam_args)
                _G_T_9118 = glam_transpose(G, (1, 0,))
            else
                __G_T_9118_found_9171 = glam_release!(__G_T_9118_found_9171, glam_args)
                _G_T_9118 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_9118_staged_9323 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                (_G_T_9118, _bucket_9071, _condition_9077, _delta_9056, _start_9057, D, G, ) = kernel_b570ef42055a42479a85f01e03c03c3d(G, _bucket_9071, _condition_9077, _delta_9056, _start_9057, D, _G_T_9118, __G_T_9118_staged_9323, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_9118_staged_9323, 0), finch_size(__G_T_9118_staged_9323, 1))
                __G_T_9118_staged_9323 = glam_release!(__G_T_9118_staged_9323, glam_args)
            end
            _G_stored_9121 = glam_dimension_size(G, 1)
            __G_T_9118_stored_9120 = glam_dimension_size(_G_T_9118, 1)
            _G_nonfill_9099 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            (__G_T_9118_stored_9120, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _condition_9077, _delta_9056, _start_9057, D, G, ) = kernel_25f6dfab9a734a5d9da117540e00ca1e(G, __G_T_9118_stored_9120, _G_T_9118, _G_stored_9121, _bucket_9071, _condition_9077, _delta_9056, _start_9057, D, _G_nonfill_9099, finch_size(G, 0), finch_size(G, 1))
            __G_T_9125_stored_9128 = glam_dimension_size(_G_T_9118, 1)
            while _condition_9077[]
                _condition_9077 = glam_release!(_condition_9077, glam_args)
                _lo_9074 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_9075 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_9058 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _count_9073 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_9076 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9118_stored_9120, __G_T_9125_stored_9128, _D_frontier_9058, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _condition_9076, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, G, ) = kernel_cdf78004b8764ce8a30e542dffa3c23a(_start_9057, _bucket_9071, _delta_9056, D, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _G_T_9118, _G_nonfill_9099, _G_stored_9121, G, _lo_9074, _hi_9075, _D_frontier_9058, _count_9073, _condition_9076, finch_size(D, 0), finch_size(_D_frontier_9058, 0))
                _count_9073 = glam_release!(_count_9073, glam_args)
                while _condition_9076[]
                    _condition_9076 = glam_release!(_condition_9076, glam_args)
                    __D_frontier_9058_prev_9088 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_9058, 0), ))
                    (__D_frontier_9058_prev_9088, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _D_frontier_9058, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, G, ) = kernel_6a3929e924c745e49a980586863b6a82(_D_frontier_9058, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, G, __D_frontier_9058_prev_9088, finch_size(_D_frontier_9058, 0))
                    __D_frontier_9058_stored_9119 = glam_dimension_size(_D_frontier_9058, 0)
                    _push_pull_cost_9122 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_9123 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_9124 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_9058_prev_9088, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _D_frontier_9058, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _push_pull_condition_9124, _start_9057, D, G, ) = kernel_8868e6b3e7054a92982660e09180c8ea(_G_T_9118, __D_frontier_9058_stored_9119, __G_T_9118_stored_9120, G, _G_stored_9121, __D_frontier_9058_prev_9088, __G_T_9125_stored_9128, _D_frontier_9058, _G_nonfill_9099, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, _push_pull_cost_9122, _push_pull_cost_9123, _push_pull_condition_9124)
                    __D_frontier_9058_stored_9119 = glam_release!(__D_frontier_9058_stored_9119, glam_args)
                    _push_pull_cost_9122 = glam_release!(_push_pull_cost_9122, glam_args)
                    _push_pull_cost_9123 = glam_release!(_push_pull_cost_9123, glam_args)
                    if _push_pull_condition_9124[]
                        _push_pull_condition_9124 = glam_release!(_push_pull_condition_9124, glam_args)
                        _D_reached_9059 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_T_9118, 0), ))
                        _short_circuit_9535 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_9058_prev_9088, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _D_reached_9059, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, G, ) = kernel_19f3086c54924c5bb954f94ba806fdcd(_D_frontier_9058, _G_T_9118, __D_frontier_9058_prev_9088, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, G, _D_reached_9059, _short_circuit_9535, finch_size(_D_frontier_9058, 0), finch_size(_G_T_9118, 0))
                        _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                        _short_circuit_9535 = glam_release!(_short_circuit_9535, glam_args)
                    else
                        _push_pull_condition_9124 = glam_release!(_push_pull_condition_9124, glam_args)
                        _D_reached_9059 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 1), ))
                        (__D_frontier_9058_prev_9088, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _D_reached_9059, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, G, ) = kernel_8cbd5be88d7c4d1c900e0ddf1259e70f(_D_frontier_9058, G, __D_frontier_9058_prev_9088, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, _D_reached_9059, finch_size(_D_frontier_9058, 0), finch_size(G, 1))
                        _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                    end
                    _D_frontier_9058 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_9059, 0), ))
                    _count_9073 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_9076 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_9058_prev_9088, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _D_frontier_9058, _D_reached_9059, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _condition_9076, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, G, ) = kernel_9e80eac0412441648d765f1ce0655b48(_D_reached_9059, _lo_9074, _hi_9075, D, __D_frontier_9058_prev_9088, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _delta_9056, _start_9057, G, _D_frontier_9058, _count_9073, _condition_9076, finch_size(_D_reached_9059, 0), finch_size(_D_frontier_9058, 0))
                    _count_9073 = glam_release!(_count_9073, glam_args)
                    while _condition_9076[]
                        _condition_9076 = glam_release!(_condition_9076, glam_args)
                        _active_9089 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_9058_prev_9088, 0), ))
                        _active_result_9100 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(_G_nonfill_9099, 1), ))
                        (__D_frontier_9058_prev_9088, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _D_frontier_9058, _D_reached_9059, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _active_result_9100, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, G, ) = kernel_2b5c4d2e06ac4888963aeb02fd2445f5(__D_frontier_9058_prev_9088, _D_frontier_9058, _G_nonfill_9099, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _D_reached_9059, _G_T_9118, _G_stored_9121, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, G, _active_9089, _active_result_9100, finch_size(__D_frontier_9058_prev_9088, 0), finch_size(_G_nonfill_9099, 1), finch_size(_active_9089, 0))
                        _active_9089 = glam_release!(_active_9089, glam_args)
                        __active_result_9100_stored_9126 = glam_dimension_size(_active_result_9100, 0)
                        __D_frontier_9058_stored_9127 = glam_dimension_size(_D_frontier_9058, 0)
                        _push_pull_cost_9130 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_9131 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_9132 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_frontier_9058_prev_9088, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _D_frontier_9058, _D_reached_9059, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _active_result_9100, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _push_pull_condition_9132, _start_9057, D, G, ) = kernel_394b18577c154dbead5eb2f699349b77(__active_result_9100_stored_9126, _G_T_9118, __D_frontier_9058_stored_9127, __G_T_9125_stored_9128, G, _G_stored_9121, __D_frontier_9058_prev_9088, __G_T_9118_stored_9120, _D_frontier_9058, _D_reached_9059, _G_nonfill_9099, _active_result_9100, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, _push_pull_cost_9130, _push_pull_cost_9131, _push_pull_condition_9132)
                        __D_frontier_9058_stored_9127 = glam_release!(__D_frontier_9058_stored_9127, glam_args)
                        __active_result_9100_stored_9126 = glam_release!(__active_result_9100_stored_9126, glam_args)
                        _push_pull_cost_9130 = glam_release!(_push_pull_cost_9130, glam_args)
                        _push_pull_cost_9131 = glam_release!(_push_pull_cost_9131, glam_args)
                        if _push_pull_condition_9132[]
                            _push_pull_condition_9132 = glam_release!(_push_pull_condition_9132, glam_args)
                            __D_reached_9059_new_9097 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9100, 0), ))
                            _short_circuit_9772 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (__D_frontier_9058_prev_9088, __D_reached_9059_new_9097, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _D_reached_9059, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _active_result_9100, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, G, ) = kernel_9cce87d32786477c830118936fffd16e(_active_result_9100, _D_frontier_9058, _G_T_9118, __D_frontier_9058_prev_9088, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _D_reached_9059, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, G, __D_reached_9059_new_9097, _short_circuit_9772, finch_size(_active_result_9100, 0), finch_size(_D_frontier_9058, 0))
                            _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                            _short_circuit_9772 = glam_release!(_short_circuit_9772, glam_args)
                        else
                            _push_pull_condition_9132 = glam_release!(_push_pull_condition_9132, glam_args)
                            __D_reached_9059_new_9097 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9100, 0), ))
                            (__D_frontier_9058_prev_9088, __D_reached_9059_new_9097, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _D_reached_9059, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _active_result_9100, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, G, ) = kernel_f7719727f8704ca4a2923831e6048c81(_active_result_9100, _D_frontier_9058, G, __D_frontier_9058_prev_9088, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _D_reached_9059, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, __D_reached_9059_new_9097, finch_size(_active_result_9100, 0), finch_size(_D_frontier_9058, 0))
                            _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                        end
                        __D_reached_9059_merged_9098 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9100, 0), ))
                        _D_frontier_9058 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9100, 0), ))
                        _count_9073 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_9076 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_9059, glam_args)
                        (__D_frontier_9058_prev_9088, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _D_frontier_9058, _D_reached_9059, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _condition_9076, _delta_9056, _hi_9075, _lo_9074, _start_9057, D, G, ) = kernel_8ec8845aa12f41108bd6c5c63057f75e(_active_result_9100, __D_reached_9059_new_9097, _D_reached_9059, _lo_9074, _hi_9075, D, __D_frontier_9058_prev_9088, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _delta_9056, _start_9057, G, __D_reached_9059_merged_9098, _D_frontier_9058, _count_9073, _condition_9076, finch_size(_active_result_9100, 0), finch_size(__D_reached_9059_merged_9098, 0), finch_size(_D_frontier_9058, 0))
                        __D_reached_9059_new_9097 = glam_release!(__D_reached_9059_new_9097, glam_args)
                        _active_result_9100 = glam_release!(_active_result_9100, glam_args)
                        _count_9073 = glam_release!(_count_9073, glam_args)
                    end
                    _condition_9076 = glam_release!(_condition_9076, glam_args)
                    break
                end
                _condition_9076 = glam_release!(_condition_9076, glam_args)
                _remaining_9072 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_9077 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9118_stored_9120, __G_T_9125_stored_9128, _G_T_9118, _G_nonfill_9099, _G_stored_9121, _bucket_9071, _condition_9077, _delta_9056, _start_9057, D, G, ) = kernel_a801fd89ed5b41d9b8c43169d4d50852(_bucket_9071, D, _start_9057, _delta_9056, __G_T_9118_stored_9120, __G_T_9125_stored_9128, _G_T_9118, _G_nonfill_9099, _G_stored_9121, G, _remaining_9072, _condition_9077, finch_size(D, 0))
                _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                _hi_9075 = glam_release!(_hi_9075, glam_args)
                _lo_9074 = glam_release!(_lo_9074, glam_args)
                _remaining_9072 = glam_release!(_remaining_9072, glam_args)
            end
            _condition_9077 = glam_release!(_condition_9077, glam_args)
            __G_T_9118_stored_9120 = glam_release!(__G_T_9118_stored_9120, glam_args)
            __G_T_9125_stored_9128 = glam_release!(__G_T_9125_stored_9128, glam_args)
            _G_T_9118 = glam_release!(_G_T_9118, glam_args)
            _G_nonfill_9099 = glam_release!(_G_nonfill_9099, glam_args)
            _G_stored_9121 = glam_release!(_G_stored_9121, glam_args)
            _bucket_9071 = glam_release!(_bucket_9071, glam_args)
            _delta_9056 = glam_release!(_delta_9056, glam_args)
            _start_9057 = glam_release!(_start_9057, glam_args)
        else
            _condition_9085 = glam_release!(_condition_9085, glam_args)
            _G_L_9064 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_9067 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_9078 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_9079 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_9084 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_9067, _G_L_9064, _bucket_9078, _condition_9084, _delta_9056, _start_9057, D, ) = kernel_ab5be5d5177a4b968c9f7f8789701a44(_delta_9056, G, _start_9057, D, _G_L_9064, _G_H_9067, _bucket_9078, _remaining_9079, _condition_9084, finch_size(G, 0), finch_size(G, 1))
            _remaining_9079 = glam_release!(_remaining_9079, glam_args)
            while _condition_9084[]
                _condition_9084 = glam_release!(_condition_9084, glam_args)
                _lo_9081 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_9082 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_9058 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _count_9080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_9083 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_9058, _G_H_9067, _G_L_9064, _bucket_9078, _condition_9083, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_41ed15b26ed94332a87a745eb841baf7(_start_9057, _bucket_9078, _delta_9056, D, _G_H_9067, _G_L_9064, _lo_9081, _hi_9082, _D_frontier_9058, _count_9080, _condition_9083, finch_size(D, 0), finch_size(_D_frontier_9058, 0))
                _count_9080 = glam_release!(_count_9080, glam_args)
                while _condition_9083[]
                    _condition_9083 = glam_release!(_condition_9083, glam_args)
                    __D_frontier_9058_prev_9090 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_9058, 0), ))
                    _D_reached_9059 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_9058, 0), ))
                    _count_9080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_9083 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_frontier_9058_prev_9090, _D_frontier_9058 = _D_frontier_9058, __D_frontier_9058_prev_9090
                    (__D_frontier_9058_prev_9090, _D_frontier_9058, _D_reached_9059, _G_H_9067, _G_L_9064, _bucket_9078, _condition_9083, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_a61071df2e0649fe8bc6fb719b80d6ce(_D_frontier_9058, _G_L_9064, _lo_9081, _hi_9082, D, _G_H_9067, _bucket_9078, _delta_9056, _start_9057, __D_frontier_9058_prev_9090, _D_reached_9059, _count_9080, _condition_9083, finch_size(_D_frontier_9058, 0), finch_size(_G_L_9064, 1), finch_size(__D_frontier_9058_prev_9090, 0), finch_size(_D_reached_9059, 0))
                    _count_9080 = glam_release!(_count_9080, glam_args)
                    ___G_L_9064_T_9133_found_9174 = glam_has_transpose(_G_L_9064, (1, 0,))
                    if ___G_L_9064_T_9133_found_9174[]
                        ___G_L_9064_T_9133_found_9174 = glam_release!(___G_L_9064_T_9133_found_9174, glam_args)
                        __G_L_9064_T_9133 = glam_transpose(_G_L_9064, (1, 0,))
                    else
                        ___G_L_9064_T_9133_found_9174 = glam_release!(___G_L_9064_T_9133_found_9174, glam_args)
                        __G_L_9064_T_9133 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_9064, 1), finch_size(_G_L_9064, 0), ))
                        ___G_L_9064_T_9133_staged_10033 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_9064, 1), finch_size(_G_L_9064, 0), ))
                        (__D_frontier_9058_prev_9090, __G_L_9064_T_9133, _D_frontier_9058, _D_reached_9059, _G_H_9067, _G_L_9064, _bucket_9078, _condition_9083, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_9a81846308e240e1835c4a69295071b6(_G_L_9064, __D_frontier_9058_prev_9090, _D_frontier_9058, _D_reached_9059, _G_H_9067, _bucket_9078, _condition_9083, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, __G_L_9064_T_9133, ___G_L_9064_T_9133_staged_10033, finch_size(_G_L_9064, 0), finch_size(_G_L_9064, 1), finch_size(___G_L_9064_T_9133_staged_10033, 0), finch_size(___G_L_9064_T_9133_staged_10033, 1))
                        ___G_L_9064_T_9133_staged_10033 = glam_release!(___G_L_9064_T_9133_staged_10033, glam_args)
                    end
                    __G_L_9064_stored_9137 = glam_dimension_size(_G_L_9064, 1)
                    __G_L_9064_nonfill_9113 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_9064, 0), finch_size(_G_L_9064, 1), ))
                    (__D_frontier_9058_prev_9090, __G_L_9064_T_9133, __G_L_9064_nonfill_9113, __G_L_9064_stored_9137, _D_frontier_9058, _D_reached_9059, _G_H_9067, _G_L_9064, _bucket_9078, _condition_9083, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_5c9fd5499bc443449dbcbc7552b2dd3b(_G_L_9064, __D_frontier_9058_prev_9090, __G_L_9064_T_9133, __G_L_9064_stored_9137, _D_frontier_9058, _D_reached_9059, _G_H_9067, _bucket_9078, _condition_9083, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, __G_L_9064_nonfill_9113, finch_size(_G_L_9064, 0), finch_size(_G_L_9064, 1))
                    ___G_L_9064_T_9133_stored_9136 = glam_dimension_size(__G_L_9064_T_9133, 1)
                    while _condition_9083[]
                        _condition_9083 = glam_release!(_condition_9083, glam_args)
                        _active_9091 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_9058_prev_9090, 0), ))
                        _active_result_9114 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__G_L_9064_nonfill_9113, 1), ))
                        (___G_L_9064_T_9133_stored_9136, __D_frontier_9058_prev_9090, __G_L_9064_T_9133, __G_L_9064_nonfill_9113, __G_L_9064_stored_9137, _D_frontier_9058, _D_reached_9059, _G_H_9067, _G_L_9064, _active_result_9114, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_a25b5ebade84465ba3a89032902575e1(__D_frontier_9058_prev_9090, _D_frontier_9058, __G_L_9064_nonfill_9113, ___G_L_9064_T_9133_stored_9136, __G_L_9064_T_9133, __G_L_9064_stored_9137, _D_reached_9059, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, _active_9091, _active_result_9114, finch_size(__D_frontier_9058_prev_9090, 0), finch_size(__G_L_9064_nonfill_9113, 1), finch_size(_active_9091, 0))
                        _active_9091 = glam_release!(_active_9091, glam_args)
                        __active_result_9114_stored_9134 = glam_dimension_size(_active_result_9114, 0)
                        __D_frontier_9058_stored_9135 = glam_dimension_size(_D_frontier_9058, 0)
                        _push_pull_cost_9138 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_9139 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_9140 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_L_9064_T_9133_stored_9136, __D_frontier_9058_prev_9090, __G_L_9064_T_9133, __G_L_9064_nonfill_9113, __G_L_9064_stored_9137, _D_frontier_9058, _D_reached_9059, _G_H_9067, _G_L_9064, _active_result_9114, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _push_pull_condition_9140, _start_9057, D, ) = kernel_744bef6b110145cf9ae6e6de9d9b9cee(__active_result_9114_stored_9134, __G_L_9064_T_9133, __D_frontier_9058_stored_9135, ___G_L_9064_T_9133_stored_9136, _G_L_9064, __G_L_9064_stored_9137, __D_frontier_9058_prev_9090, __G_L_9064_nonfill_9113, _D_frontier_9058, _D_reached_9059, _G_H_9067, _active_result_9114, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, _push_pull_cost_9138, _push_pull_cost_9139, _push_pull_condition_9140)
                        __D_frontier_9058_stored_9135 = glam_release!(__D_frontier_9058_stored_9135, glam_args)
                        __active_result_9114_stored_9134 = glam_release!(__active_result_9114_stored_9134, glam_args)
                        _push_pull_cost_9138 = glam_release!(_push_pull_cost_9138, glam_args)
                        _push_pull_cost_9139 = glam_release!(_push_pull_cost_9139, glam_args)
                        if _push_pull_condition_9140[]
                            _push_pull_condition_9140 = glam_release!(_push_pull_condition_9140, glam_args)
                            __D_reached_9059_new_9111 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9114, 0), ))
                            _short_circuit_10229 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (___G_L_9064_T_9133_stored_9136, __D_frontier_9058_prev_9090, __D_reached_9059_new_9111, __G_L_9064_T_9133, __G_L_9064_nonfill_9113, __G_L_9064_stored_9137, _D_reached_9059, _G_H_9067, _G_L_9064, _active_result_9114, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_bb1361364beb4688ba6e963e1194c3c8(_active_result_9114, _D_frontier_9058, __G_L_9064_T_9133, ___G_L_9064_T_9133_stored_9136, __D_frontier_9058_prev_9090, __G_L_9064_nonfill_9113, __G_L_9064_stored_9137, _D_reached_9059, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, __D_reached_9059_new_9111, _short_circuit_10229, finch_size(_active_result_9114, 0), finch_size(_D_frontier_9058, 0))
                            _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                            _short_circuit_10229 = glam_release!(_short_circuit_10229, glam_args)
                        else
                            _push_pull_condition_9140 = glam_release!(_push_pull_condition_9140, glam_args)
                            __D_reached_9059_new_9111 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9114, 0), ))
                            (___G_L_9064_T_9133_stored_9136, __D_frontier_9058_prev_9090, __D_reached_9059_new_9111, __G_L_9064_T_9133, __G_L_9064_nonfill_9113, __G_L_9064_stored_9137, _D_reached_9059, _G_H_9067, _G_L_9064, _active_result_9114, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_fc78763d1588482fb6f7f50fd483e005(_active_result_9114, _D_frontier_9058, _G_L_9064, ___G_L_9064_T_9133_stored_9136, __D_frontier_9058_prev_9090, __G_L_9064_T_9133, __G_L_9064_nonfill_9113, __G_L_9064_stored_9137, _D_reached_9059, _G_H_9067, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, __D_reached_9059_new_9111, finch_size(_active_result_9114, 0), finch_size(_D_frontier_9058, 0))
                            _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                        end
                        __D_reached_9059_merged_9112 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9114, 0), ))
                        _D_frontier_9058 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9114, 0), ))
                        _count_9080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_9083 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_9059, glam_args)
                        (___G_L_9064_T_9133_stored_9136, __D_frontier_9058_prev_9090, __G_L_9064_T_9133, __G_L_9064_nonfill_9113, __G_L_9064_stored_9137, _D_frontier_9058, _D_reached_9059, _G_H_9067, _G_L_9064, _bucket_9078, _condition_9083, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_0a1706eff26642b3a64e5b53bb043bcd(_active_result_9114, __D_reached_9059_new_9111, _D_reached_9059, _lo_9081, _hi_9082, D, ___G_L_9064_T_9133_stored_9136, __D_frontier_9058_prev_9090, __G_L_9064_T_9133, __G_L_9064_nonfill_9113, __G_L_9064_stored_9137, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _start_9057, __D_reached_9059_merged_9112, _D_frontier_9058, _count_9080, _condition_9083, finch_size(_active_result_9114, 0), finch_size(__D_reached_9059_merged_9112, 0), finch_size(_D_frontier_9058, 0))
                        __D_reached_9059_new_9111 = glam_release!(__D_reached_9059_new_9111, glam_args)
                        _active_result_9114 = glam_release!(_active_result_9114, glam_args)
                        _count_9080 = glam_release!(_count_9080, glam_args)
                    end
                    _condition_9083 = glam_release!(_condition_9083, glam_args)
                    break
                end
                _condition_9083 = glam_release!(_condition_9083, glam_args)
                _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                _D_frontier_9058 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _D_reached_9059 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                _remaining_9079 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_9084 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_9058_prev_9092, __D_reached_9059_last_9094, _G_H_9067, _G_L_9064, _bucket_9078, _condition_9084, _delta_9056, _start_9057, D, ) = kernel_a2cc6ab95c9447268687c218402ab977(D, _lo_9081, _hi_9082, _G_H_9067, _bucket_9078, _start_9057, _delta_9056, _G_L_9064, _D_frontier_9058, _D_reached_9059, _remaining_9079, _condition_9084, finch_size(D, 0), finch_size(_G_H_9067, 1), finch_size(_D_frontier_9058, 0), finch_size(_D_reached_9059, 0))
                _hi_9082 = glam_release!(_hi_9082, glam_args)
                _lo_9081 = glam_release!(_lo_9081, glam_args)
                _remaining_9079 = glam_release!(_remaining_9079, glam_args)
                ___G_L_9064_T_9141_found_9177 = glam_has_transpose(_G_L_9064, (1, 0,))
                if ___G_L_9064_T_9141_found_9177[]
                    ___G_L_9064_T_9141_found_9177 = glam_release!(___G_L_9064_T_9141_found_9177, glam_args)
                    __G_L_9064_T_9141 = glam_transpose(_G_L_9064, (1, 0,))
                else
                    ___G_L_9064_T_9141_found_9177 = glam_release!(___G_L_9064_T_9141_found_9177, glam_args)
                    __G_L_9064_T_9141 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_9064, 1), finch_size(_G_L_9064, 0), ))
                    ___G_L_9064_T_9141_staged_10391 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_9064, 1), finch_size(_G_L_9064, 0), ))
                    (__D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_L_9064_T_9141, _G_H_9067, _G_L_9064, _bucket_9078, _condition_9084, _delta_9056, _start_9057, D, ) = kernel_544a42f131574412b33c95f4fdfa92fa(_G_L_9064, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, _G_H_9067, _bucket_9078, _condition_9084, _delta_9056, _start_9057, D, __G_L_9064_T_9141, ___G_L_9064_T_9141_staged_10391, finch_size(_G_L_9064, 0), finch_size(_G_L_9064, 1), finch_size(___G_L_9064_T_9141_staged_10391, 0), finch_size(___G_L_9064_T_9141_staged_10391, 1))
                    ___G_L_9064_T_9141_staged_10391 = glam_release!(___G_L_9064_T_9141_staged_10391, glam_args)
                end
                __G_L_9064_stored_9144 = glam_dimension_size(_G_L_9064, 1)
                ___G_H_9067_T_9156_found_9180 = glam_has_transpose(_G_H_9067, (1, 0,))
                if ___G_H_9067_T_9156_found_9180[]
                    ___G_H_9067_T_9156_found_9180 = glam_release!(___G_H_9067_T_9156_found_9180, glam_args)
                    __G_H_9067_T_9156 = glam_transpose(_G_H_9067, (1, 0,))
                else
                    ___G_H_9067_T_9156_found_9180 = glam_release!(___G_H_9067_T_9156_found_9180, glam_args)
                    __G_H_9067_T_9156 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_H_9067, 1), finch_size(_G_H_9067, 0), ))
                    ___G_H_9067_T_9156_staged_10429 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_9067, 1), finch_size(_G_H_9067, 0), ))
                    (__D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_L_9064_T_9141, __G_L_9064_stored_9144, _G_H_9067, _G_L_9064, _bucket_9078, _condition_9084, _delta_9056, _start_9057, D, ) = kernel_42b235135a634edeb90db29a60fa2f41(_G_H_9067, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_L_9064_T_9141, __G_L_9064_stored_9144, _G_L_9064, _bucket_9078, _condition_9084, _delta_9056, _start_9057, D, __G_H_9067_T_9156, ___G_H_9067_T_9156_staged_10429, finch_size(_G_H_9067, 0), finch_size(_G_H_9067, 1), finch_size(___G_H_9067_T_9156_staged_10429, 0), finch_size(___G_H_9067_T_9156_staged_10429, 1))
                    ___G_H_9067_T_9156_staged_10429 = glam_release!(___G_H_9067_T_9156_staged_10429, glam_args)
                end
                __G_H_9067_stored_9160 = glam_dimension_size(_G_H_9067, 1)
                ___G_L_9064_T_9141_stored_9143 = glam_dimension_size(__G_L_9064_T_9141, 1)
                __G_H_9067_nonfill_9109 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_H_9067, 0), finch_size(_G_H_9067, 1), ))
                (___G_L_9064_T_9141_stored_9143, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_stored_9144, _G_H_9067, _G_L_9064, _bucket_9078, _condition_9084, _delta_9056, _start_9057, D, ) = kernel_c95166c6f5b941d5926e79c330563722(_G_H_9067, ___G_L_9064_T_9141_stored_9143, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_stored_9144, _G_L_9064, _bucket_9078, _condition_9084, _delta_9056, _start_9057, D, __G_H_9067_nonfill_9109, finch_size(_G_H_9067, 0), finch_size(_G_H_9067, 1))
                ___G_H_9067_T_9156_stored_9159 = glam_dimension_size(__G_H_9067_T_9156, 1)
                __G_L_9064_nonfill_9104 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_9064, 0), finch_size(_G_L_9064, 1), ))
                (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _G_H_9067, _G_L_9064, _bucket_9078, _condition_9084, _delta_9056, _start_9057, D, ) = kernel_48dfbdaea2d54b7bb8de03972892e513(_G_L_9064, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_stored_9144, _G_H_9067, _bucket_9078, _condition_9084, _delta_9056, _start_9057, D, __G_L_9064_nonfill_9104, finch_size(_G_L_9064, 0), finch_size(_G_L_9064, 1))
                ___G_L_9064_T_9148_stored_9151 = glam_dimension_size(__G_L_9064_T_9141, 1)
                while _condition_9084[]
                    _condition_9084 = glam_release!(_condition_9084, glam_args)
                    _lo_9081 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_9082 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_frontier_9058 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                    _count_9080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_9083 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_frontier_9058, _G_H_9067, _G_L_9064, _bucket_9078, _condition_9083, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_7238228e45474759b4b373a6f611d938(_start_9057, _bucket_9078, _delta_9056, D, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _G_H_9067, _G_L_9064, _lo_9081, _hi_9082, _D_frontier_9058, _count_9080, _condition_9083, finch_size(D, 0), finch_size(_D_frontier_9058, 0))
                    _count_9080 = glam_release!(_count_9080, glam_args)
                    while _condition_9083[]
                        _condition_9083 = glam_release!(_condition_9083, glam_args)
                        __D_frontier_9058_prev_9090 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_frontier_9058, 0), ))
                        (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_frontier_9058, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_fb22849e21bb482ebf2aed97aff45569(_D_frontier_9058, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, __D_frontier_9058_prev_9090, finch_size(_D_frontier_9058, 0))
                        __D_frontier_9058_stored_9142 = glam_dimension_size(_D_frontier_9058, 0)
                        _push_pull_cost_9145 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_9146 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_9147 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_frontier_9058, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _push_pull_condition_9147, _start_9057, D, ) = kernel_f82f840118c442debc98f37d87c925d8(__G_L_9064_T_9141, __D_frontier_9058_stored_9142, ___G_L_9064_T_9141_stored_9143, _G_L_9064, __G_L_9064_stored_9144, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_nonfill_9104, _D_frontier_9058, _G_H_9067, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, _push_pull_cost_9145, _push_pull_cost_9146, _push_pull_condition_9147)
                        __D_frontier_9058_stored_9142 = glam_release!(__D_frontier_9058_stored_9142, glam_args)
                        _push_pull_cost_9145 = glam_release!(_push_pull_cost_9145, glam_args)
                        _push_pull_cost_9146 = glam_release!(_push_pull_cost_9146, glam_args)
                        if _push_pull_condition_9147[]
                            _push_pull_condition_9147 = glam_release!(_push_pull_condition_9147, glam_args)
                            _D_reached_9059 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__G_L_9064_T_9141, 0), ))
                            _short_circuit_10825 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_reached_9059, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_2ae3bb1835b04d55b78c78b9b17f540d(_D_frontier_9058, __G_L_9064_T_9141, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, _D_reached_9059, _short_circuit_10825, finch_size(_D_frontier_9058, 0), finch_size(__G_L_9064_T_9141, 0))
                            _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                            _short_circuit_10825 = glam_release!(_short_circuit_10825, glam_args)
                        else
                            _push_pull_condition_9147 = glam_release!(_push_pull_condition_9147, glam_args)
                            _D_reached_9059 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_9064, 1), ))
                            (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_reached_9059, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_6eac5d8d39e544be8406f3ecdf9205d2(_D_frontier_9058, _G_L_9064, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _G_H_9067, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, _D_reached_9059, finch_size(_D_frontier_9058, 0), finch_size(_G_L_9064, 1))
                            _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                        end
                        _D_frontier_9058 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_9059, 0), ))
                        _count_9080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        _condition_9083 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_frontier_9058, _D_reached_9059, _G_H_9067, _G_L_9064, _bucket_9078, _condition_9083, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_d12f3b98e6db497e97906eea8e10e3d2(_D_reached_9059, _lo_9081, _hi_9082, D, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _start_9057, _D_frontier_9058, _count_9080, _condition_9083, finch_size(_D_reached_9059, 0), finch_size(_D_frontier_9058, 0))
                        _count_9080 = glam_release!(_count_9080, glam_args)
                        while _condition_9083[]
                            _condition_9083 = glam_release!(_condition_9083, glam_args)
                            _active_9091 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_9058_prev_9090, 0), ))
                            _active_result_9105 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__G_L_9064_nonfill_9104, 1), ))
                            (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_frontier_9058, _D_reached_9059, _G_H_9067, _G_L_9064, _active_result_9105, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_3d4f66cf814f4d0a95430a047c56d83a(__D_frontier_9058_prev_9090, _D_frontier_9058, __G_L_9064_nonfill_9104, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_stored_9144, _D_reached_9059, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, _active_9091, _active_result_9105, finch_size(__D_frontier_9058_prev_9090, 0), finch_size(__G_L_9064_nonfill_9104, 1), finch_size(_active_9091, 0))
                            _active_9091 = glam_release!(_active_9091, glam_args)
                            __active_result_9105_stored_9149 = glam_dimension_size(_active_result_9105, 0)
                            __D_frontier_9058_stored_9150 = glam_dimension_size(_D_frontier_9058, 0)
                            _push_pull_cost_9153 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_cost_9154 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            _push_pull_condition_9155 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_frontier_9058, _D_reached_9059, _G_H_9067, _G_L_9064, _active_result_9105, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _push_pull_condition_9155, _start_9057, D, ) = kernel_cae75b95e7c9463188b1ea0ff1e1ac3a(__active_result_9105_stored_9149, __G_L_9064_T_9141, __D_frontier_9058_stored_9150, ___G_L_9064_T_9148_stored_9151, _G_L_9064, __G_L_9064_stored_9144, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_nonfill_9104, _D_frontier_9058, _D_reached_9059, _G_H_9067, _active_result_9105, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, _push_pull_cost_9153, _push_pull_cost_9154, _push_pull_condition_9155)
                            __D_frontier_9058_stored_9150 = glam_release!(__D_frontier_9058_stored_9150, glam_args)
                            __active_result_9105_stored_9149 = glam_release!(__active_result_9105_stored_9149, glam_args)
                            _push_pull_cost_9153 = glam_release!(_push_pull_cost_9153, glam_args)
                            _push_pull_cost_9154 = glam_release!(_push_pull_cost_9154, glam_args)
                            if _push_pull_condition_9155[]
                                _push_pull_condition_9155 = glam_release!(_push_pull_condition_9155, glam_args)
                                __D_reached_9059_new_9102 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9105, 0), ))
                                _short_circuit_11172 = Finch.ShortCircuitScalar{Inf, Float64}()
                                (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __D_reached_9059_new_9102, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_reached_9059, _G_H_9067, _G_L_9064, _active_result_9105, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_3c3baaad574f46f4a0a5cee87d82a037(_active_result_9105, _D_frontier_9058, __G_L_9064_T_9141, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_reached_9059, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, __D_reached_9059_new_9102, _short_circuit_11172, finch_size(_active_result_9105, 0), finch_size(_D_frontier_9058, 0))
                                _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                                _short_circuit_11172 = glam_release!(_short_circuit_11172, glam_args)
                            else
                                _push_pull_condition_9155 = glam_release!(_push_pull_condition_9155, glam_args)
                                __D_reached_9059_new_9102 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9105, 0), ))
                                (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __D_reached_9059_new_9102, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_reached_9059, _G_H_9067, _G_L_9064, _active_result_9105, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_8fbccb8fd27c4905b888ab3bc5307b03(_active_result_9105, _D_frontier_9058, _G_L_9064, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_reached_9059, _G_H_9067, _bucket_9078, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, __D_reached_9059_new_9102, finch_size(_active_result_9105, 0), finch_size(_D_frontier_9058, 0))
                                _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                            end
                            __D_reached_9059_merged_9103 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9105, 0), ))
                            _D_frontier_9058 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9105, 0), ))
                            _count_9080 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            _condition_9083 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(_D_reached_9059, glam_args)
                            (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_frontier_9058, _D_reached_9059, _G_H_9067, _G_L_9064, _bucket_9078, _condition_9083, _delta_9056, _hi_9082, _lo_9081, _start_9057, D, ) = kernel_86bf70fe0d644642913022174c05dd34(_active_result_9105, __D_reached_9059_new_9102, _D_reached_9059, _lo_9081, _hi_9082, D, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9090, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _start_9057, __D_reached_9059_merged_9103, _D_frontier_9058, _count_9080, _condition_9083, finch_size(_active_result_9105, 0), finch_size(__D_reached_9059_merged_9103, 0), finch_size(_D_frontier_9058, 0))
                            __D_reached_9059_new_9102 = glam_release!(__D_reached_9059_new_9102, glam_args)
                            _active_result_9105 = glam_release!(_active_result_9105, glam_args)
                            _count_9080 = glam_release!(_count_9080, glam_args)
                        end
                        _condition_9083 = glam_release!(_condition_9083, glam_args)
                        break
                    end
                    _condition_9083 = glam_release!(_condition_9083, glam_args)
                    _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                    _D_frontier_9058 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D, 0), ))
                    _active_9093 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), ))
                    _active_result_9110 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__G_H_9067_nonfill_9109, 1), ))
                    (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_frontier_9058, _G_H_9067, _G_L_9064, _active_result_9110, _bucket_9078, _delta_9056, _start_9057, D, ) = kernel_18aa254e8bd24ed1bac0347fc0bd58a3(D, _lo_9081, _hi_9082, __D_frontier_9058_prev_9092, __G_H_9067_nonfill_9109, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _start_9057, _D_frontier_9058, _active_9093, _active_result_9110, finch_size(D, 0), finch_size(__D_frontier_9058_prev_9092, 0), finch_size(__G_H_9067_nonfill_9109, 1), finch_size(_active_9093, 0))
                    _active_9093 = glam_release!(_active_9093, glam_args)
                    _hi_9082 = glam_release!(_hi_9082, glam_args)
                    _lo_9081 = glam_release!(_lo_9081, glam_args)
                    __active_result_9110_stored_9157 = glam_dimension_size(_active_result_9110, 0)
                    __D_frontier_9058_stored_9158 = glam_dimension_size(_D_frontier_9058, 0)
                    _push_pull_cost_9161 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_9162 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_9163 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_frontier_9058, _G_H_9067, _G_L_9064, _active_result_9110, _bucket_9078, _delta_9056, _push_pull_condition_9163, _start_9057, D, ) = kernel_b283038c35514b0e94671b7939cdf9c8(__active_result_9110_stored_9157, __G_H_9067_T_9156, __D_frontier_9058_stored_9158, ___G_H_9067_T_9156_stored_9159, _G_H_9067, __G_H_9067_stored_9160, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_nonfill_9109, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _D_frontier_9058, _G_L_9064, _active_result_9110, _bucket_9078, _delta_9056, _start_9057, D, _push_pull_cost_9161, _push_pull_cost_9162, _push_pull_condition_9163)
                    __D_frontier_9058_stored_9158 = glam_release!(__D_frontier_9058_stored_9158, glam_args)
                    __active_result_9110_stored_9157 = glam_release!(__active_result_9110_stored_9157, glam_args)
                    _push_pull_cost_9161 = glam_release!(_push_pull_cost_9161, glam_args)
                    _push_pull_cost_9162 = glam_release!(_push_pull_cost_9162, glam_args)
                    if _push_pull_condition_9163[]
                        _push_pull_condition_9163 = glam_release!(_push_pull_condition_9163, glam_args)
                        __D_reached_9059_new_9107 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9110, 0), ))
                        _short_circuit_11459 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __D_reached_9059_new_9107, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _G_H_9067, _G_L_9064, _active_result_9110, _bucket_9078, _delta_9056, _start_9057, D, ) = kernel_1bd5ded9fa2b45d5b008416fa661fc62(_active_result_9110, _D_frontier_9058, __G_H_9067_T_9156, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _G_H_9067, _G_L_9064, _bucket_9078, _delta_9056, _start_9057, D, __D_reached_9059_new_9107, _short_circuit_11459, finch_size(_active_result_9110, 0), finch_size(_D_frontier_9058, 0))
                        _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                        _short_circuit_11459 = glam_release!(_short_circuit_11459, glam_args)
                    else
                        _push_pull_condition_9163 = glam_release!(_push_pull_condition_9163, glam_args)
                        __D_reached_9059_new_9107 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9110, 0), ))
                        (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __D_reached_9059_new_9107, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _G_H_9067, _G_L_9064, _active_result_9110, _bucket_9078, _delta_9056, _start_9057, D, ) = kernel_9af5e76d10e24575b83eaf30cdfe4ec5(_active_result_9110, _D_frontier_9058, _G_H_9067, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _G_L_9064, _bucket_9078, _delta_9056, _start_9057, D, __D_reached_9059_new_9107, finch_size(_active_result_9110, 0), finch_size(_D_frontier_9058, 0))
                        _D_frontier_9058 = glam_release!(_D_frontier_9058, glam_args)
                    end
                    __D_reached_9059_merged_9108 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_result_9110, 0), ))
                    _remaining_9079 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    _condition_9084 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(__D_reached_9059_last_9094, glam_args)
                    (___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9092, __D_reached_9059_last_9094, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _G_H_9067, _G_L_9064, _bucket_9078, _condition_9084, _delta_9056, _start_9057, D, ) = kernel_f97b8f8cb4f54a57af7e2ba8edf98dea(_active_result_9110, __D_reached_9059_new_9107, __D_reached_9059_last_9094, D, _bucket_9078, _start_9057, _delta_9056, ___G_H_9067_T_9156_stored_9159, ___G_L_9064_T_9141_stored_9143, ___G_L_9064_T_9148_stored_9151, __D_frontier_9058_prev_9092, __G_H_9067_T_9156, __G_H_9067_nonfill_9109, __G_H_9067_stored_9160, __G_L_9064_T_9141, __G_L_9064_nonfill_9104, __G_L_9064_stored_9144, _G_H_9067, _G_L_9064, __D_reached_9059_merged_9108, _remaining_9079, _condition_9084, finch_size(_active_result_9110, 0), finch_size(D, 0), finch_size(__D_reached_9059_merged_9108, 0))
                    __D_reached_9059_new_9107 = glam_release!(__D_reached_9059_new_9107, glam_args)
                    _active_result_9110 = glam_release!(_active_result_9110, glam_args)
                    _remaining_9079 = glam_release!(_remaining_9079, glam_args)
                end
                _condition_9084 = glam_release!(_condition_9084, glam_args)
                break
            end
            _condition_9084 = glam_release!(_condition_9084, glam_args)
            _G_H_9067 = glam_release!(_G_H_9067, glam_args)
            _G_L_9064 = glam_release!(_G_L_9064, glam_args)
            _bucket_9078 = glam_release!(_bucket_9078, glam_args)
            _delta_9056 = glam_release!(_delta_9056, glam_args)
            _start_9057 = glam_release!(_start_9057, glam_args)
        end
    else
        _condition_9087 = glam_release!(_condition_9087, glam_args)
        _changed_9196 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_9196, D, G, ) = kernel_f009f3d5026848b799ffc4c7373e579c(D, G, _changed_9196)
        while _changed_9196[]
            _changed_9196 = glam_release!(_changed_9196, glam_args)
            _D_prev_9095 = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(D, 0), ))
            (_D_prev_9095, D, D_new, G, ) = kernel_2612781e45354d98b5014760dbd4c91a(D, G, _D_prev_9095, D_new, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
            __G_T_9164_found_9183 = glam_has_transpose(G, (1, 0,))
            if __G_T_9164_found_9183[]
                __G_T_9164_found_9183 = glam_release!(__G_T_9164_found_9183, glam_args)
                _G_T_9164 = glam_transpose(G, (1, 0,))
            else
                __G_T_9164_found_9183 = glam_release!(__G_T_9164_found_9183, glam_args)
                _G_T_9164 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_9164_staged_11664 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                (_D_prev_9095, _G_T_9164, D, D_new, G, ) = kernel_303d6be3b511478e8119d62d77eb6c3d(G, _D_prev_9095, D, D_new, _G_T_9164, __G_T_9164_staged_11664, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_9164_staged_11664, 0), finch_size(__G_T_9164_staged_11664, 1))
                __G_T_9164_staged_11664 = glam_release!(__G_T_9164_staged_11664, glam_args)
            end
            _G_stored_9167 = glam_dimension_size(G, 1)
            __G_T_9164_stored_9166 = glam_dimension_size(_G_T_9164, 1)
            _changed_9186 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9164_stored_9166, _D_prev_9095, _G_T_9164, _G_stored_9167, _changed_9186, D, D_new, G, ) = kernel_daf6bc06431940a4b8b9a2ac14b4c886(__G_T_9164_stored_9166, _D_prev_9095, _G_T_9164, _G_stored_9167, D, D_new, G, _changed_9186)
            while _changed_9186[]
                _changed_9186 = glam_release!(_changed_9186, glam_args)
                __D_prev_9095_prev_9187 = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(_D_prev_9095, 0), ))
                _D_new_prev_9193 = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(D_new, 0), ))
                _active_9096 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_prev_9095, 0), ))
                (__D_prev_9095_prev_9187, __G_T_9164_stored_9166, _D_new_prev_9193, _D_prev_9095, _G_T_9164, _G_stored_9167, _active_9096, D, G, ) = kernel_5a531f0bcc074708b8c4d3d520335ae9(_D_prev_9095, D_new, D, __G_T_9164_stored_9166, _G_T_9164, _G_stored_9167, G, __D_prev_9095_prev_9187, _D_new_prev_9193, _active_9096, finch_size(_D_prev_9095, 0), finch_size(D_new, 0), finch_size(_active_9096, 0))
                D_new = glam_release!(D_new, glam_args)
                __active_9096_stored_9165 = glam_dimension_size(_active_9096, 0)
                _push_pull_cost_9168 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_9169 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_9170 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_prev_9095_prev_9187, __G_T_9164_stored_9166, _D_new_prev_9193, _D_prev_9095, _G_T_9164, _G_stored_9167, _active_9096, _push_pull_condition_9170, D, G, ) = kernel_92ceb9d9e53540a5abdd872374c9b746(_G_T_9164, __active_9096_stored_9165, __G_T_9164_stored_9166, G, _G_stored_9167, __D_prev_9095_prev_9187, _D_new_prev_9193, _D_prev_9095, _active_9096, D, _push_pull_cost_9168, _push_pull_cost_9169, _push_pull_condition_9170)
                __active_9096_stored_9165 = glam_release!(__active_9096_stored_9165, glam_args)
                _push_pull_cost_9168 = glam_release!(_push_pull_cost_9168, glam_args)
                _push_pull_cost_9169 = glam_release!(_push_pull_cost_9169, glam_args)
                if _push_pull_condition_9170[]
                    _push_pull_condition_9170 = glam_release!(_push_pull_condition_9170, glam_args)
                    D_new = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(_G_T_9164, 0), ))
                    _short_circuit_11782 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_prev_9095_prev_9187, __G_T_9164_stored_9166, _D_new_prev_9193, _D_prev_9095, _G_T_9164, _G_stored_9167, D, D_new, G, ) = kernel_4a0301d1528f4702950e04e1991f9759(_active_9096, _G_T_9164, __D_prev_9095_prev_9187, __G_T_9164_stored_9166, _D_new_prev_9193, _D_prev_9095, _G_stored_9167, D, G, D_new, _short_circuit_11782, finch_size(_active_9096, 0), finch_size(_G_T_9164, 0))
                    _active_9096 = glam_release!(_active_9096, glam_args)
                    _short_circuit_11782 = glam_release!(_short_circuit_11782, glam_args)
                else
                    _push_pull_condition_9170 = glam_release!(_push_pull_condition_9170, glam_args)
                    D_new = glam_acquire(glam_alloc_11, GLAM_POOL_11, (finch_size(G, 1), ))
                    (__D_prev_9095_prev_9187, __G_T_9164_stored_9166, _D_new_prev_9193, _D_prev_9095, _G_T_9164, _G_stored_9167, D, D_new, G, ) = kernel_dafea75657df487b8ed71295db828373(_active_9096, G, __D_prev_9095_prev_9187, __G_T_9164_stored_9166, _D_new_prev_9193, _D_prev_9095, _G_T_9164, _G_stored_9167, D, D_new, finch_size(_active_9096, 0), finch_size(G, 1))
                    _active_9096 = glam_release!(_active_9096, glam_args)
                end
                __D_prev_9095_changed_9189 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_changed_9192 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_new_changed_9195 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_9186 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9164_stored_9166, _D_prev_9095, _G_T_9164, _G_stored_9167, _changed_9186, D, D_new, G, ) = kernel_8eadbdad05464796bfd46fd889399c3a(D, D_new, _D_prev_9095, __D_prev_9095_prev_9187, _D_new_prev_9193, __G_T_9164_stored_9166, _G_T_9164, _G_stored_9167, G, __D_prev_9095_changed_9189, _D_changed_9192, _D_new_changed_9195, _changed_9186, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_9095, 0))
                __D_prev_9095_changed_9189 = glam_release!(__D_prev_9095_changed_9189, glam_args)
                __D_prev_9095_prev_9187 = glam_release!(__D_prev_9095_prev_9187, glam_args)
                _D_changed_9192 = glam_release!(_D_changed_9192, glam_args)
                _D_new_changed_9195 = glam_release!(_D_new_changed_9195, glam_args)
                _D_new_prev_9193 = glam_release!(_D_new_prev_9193, glam_args)
            end
            _changed_9186 = glam_release!(_changed_9186, glam_args)
            break
        end
        _changed_9196 = glam_release!(_changed_9196, glam_args)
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
