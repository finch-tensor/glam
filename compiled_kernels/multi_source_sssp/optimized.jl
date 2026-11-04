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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#2839 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#2840 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#2840, D, G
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
    Finch.@finch_kernel function kernel_aee8f65b2ca24b13a56a8f598d1c0d29(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #total#2811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #count#2812 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#2823 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#2838 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#2838, #delta#2807, #start#2808, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_70d8f4015c58459e99bad93802bee7cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v2 .= 0.0
        for v12 = 1:v8
            for v13 = 1:v9
                v2[] += ifelse(!isequal(v0[v13,v12],Inf),abs(v0[v13,v12]),0.0)
            end
        end
        v3 .= 0
        for v14 = 1:v8
            for v15 = 1:v9
                v3[] += !isequal(v0[v15,v14],Inf)
            end
        end
        v4 .= 0.0
        v4[] <<Finch.initwrite(0.0)>>= ifelse((v2[] > 0),(v2[] / v3[]),1.0)
        v5 .= Inf
        for v16 = 1:v10
            for v17 = 1:v11
                v5[] <<min>>= v1[v17,v16]
            end
        end
        v6 .= true
        for v18 = 1:v8
            for v19 = 1:v9
                v6[] &= Finch.or(isequal(v0[v19,v18],Inf),!((v4[] <= v0[v19,v18])))
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v6[]
        return v7,v4,v5,v1,v0
    end
end)

# block kernel 2
# arguments: #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2824 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#2825 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2830 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#2824, #condition#2830, #delta#2807, #start#2808, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_09948ee996dd4932bc6f272448214445(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2824 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2830 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#2875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2875_staged#3049 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #G_T#2875, #bucket#2824, #condition#2830, #delta#2807, #start#2808, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_a50836bd57364fbf83f0f001eb2941c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v14,v15)
        v7 .= Inf
        for v16 = 1:v8
            for v17 = 1:v9
                if !isequal(v0[v17,v16],Inf)
                    v7[v16,v17] <<Finch.initwrite(Inf)>>= v0[v17,v16]
                end
            end
        end
        v6 .= Inf
        for v18 = 1:v14
            for v19 = 1:v15
                if !isequal(v7[v19,v18],Inf)
                    v6[v19,v18] <<Finch.initwrite(Inf)>>= v7[v19,v18]
                end
            end
        end
        return v6,v1,v2,v3,v4,v5,v0
    end
end)

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2875_stored#2877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2824 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2830 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#2875_stored#2877, #G_T#2875, #G_nonfill#2851, #G_stored#2878, #bucket#2824, #condition#2830, #delta#2807, #start#2808, D, G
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
    Finch.@finch_kernel function kernel_210cb89cee16499aa6a6f2caf68025ce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

# block kernel 5
# arguments: #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2824 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2875_stored#2877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2826 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2829 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2875_stored#2877, #D_frontier#2809, #G_T#2875, #G_nonfill#2851, #G_stored#2878, #bucket#2824, #condition#2829, #delta#2807, #hi#2828, #lo#2827, #start#2808, D, G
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
    Finch.@finch_kernel function kernel_af1ddf979f3b4a80bd1b3aa0d5391e40(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v22,v23)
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

# block kernel 6
# arguments: #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2875_stored#2877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2824 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2809_prev#2841 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2809_prev#2841, ##G_T#2875_stored#2877, #D_frontier#2809, #G_T#2875, #G_nonfill#2851, #G_stored#2878, #bucket#2824, #delta#2807, #hi#2828, #lo#2827, #start#2808, D, G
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
    Finch.@finch_kernel function kernel_4d16751ef2224affa1f3aebc6683f114(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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

# block kernel 7
# arguments: #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#2875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2809_stored#2876 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2875_stored#2877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2809_prev#2841 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #bucket#2824 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2881 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2809_prev#2841, ##G_T#2875_stored#2877, #D_frontier#2809, #G_T#2875, #G_nonfill#2851, #G_stored#2878, #bucket#2824, #delta#2807, #hi#2828, #lo#2827, #push_pull_condition#2881, #start#2808, D, G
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
    Finch.@finch_kernel function kernel_208600bdde584c2e9888120f30dfd086(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v14[] <= v15[])
        return v6,v3,v0,v1,v7,v5,v8,v9,v10,v11,v16,v12,v13,v4
    end
end)

# block kernel 8
# arguments: #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#2875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2809_prev#2841 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2875_stored#2877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#2851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2824 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#3268 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_frontier#2809_prev#2841, ##G_T#2875_stored#2877, #D_reached#2810, #G_T#2875, #G_nonfill#2851, #G_stored#2878, #bucket#2824, #delta#2807, #hi#2828, #lo#2827, #start#2808, D, G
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
    Finch.@finch_kernel function kernel_cf352bdb6b904e1c923476671806663c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

# block kernel 9
# arguments: #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2809_prev#2841 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2875_stored#2877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2824 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2809_prev#2841, ##G_T#2875_stored#2877, #D_reached#2810, #G_T#2875, #G_nonfill#2851, #G_stored#2878, #bucket#2824, #delta#2807, #hi#2828, #lo#2827, #start#2808, D, G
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
    Finch.@finch_kernel function kernel_c446976f014b43eabb852580d5cd8493(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

# block kernel 10
# arguments: #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#2827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2809_prev#2841 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2875_stored#2877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2824 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2826 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2829 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2809_prev#2841, ##G_T#2875_stored#2877, #D_frontier#2809, #D_reached#2810, #G_T#2875, #G_nonfill#2851, #G_stored#2878, #bucket#2824, #condition#2829, #delta#2807, #hi#2828, #lo#2827, #start#2808, D, G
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
    Finch.@finch_kernel function kernel_3458ecfc8d4b47d4ab037612abdc1218(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v28,v29)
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

# block kernel 11
# arguments: ##D_frontier#2809_prev#2841 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#2827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2875_stored#2877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#2824 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#2842 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#2852 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#2810_new#2849 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2810_merged#2850 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2826 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2829 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2809_prev#2841, ##G_T#2875_stored#2877, #D_frontier#2809, #D_reached#2810, #G_T#2875, #G_nonfill#2851, #G_stored#2878, #bucket#2824, #condition#2829, #delta#2807, #hi#2828, #lo#2827, #start#2808, D, G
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
    Finch.@finch_kernel function kernel_438377ea4515491d815caa1de71da749(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v34,v35,v36,v37,v40,v41)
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

# block kernel 12
# arguments: #bucket#2824 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2875_stored#2877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#2851 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#2878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#2825 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2830 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2875_stored#2877, #G_T#2875, #G_nonfill#2851, #G_stored#2878, #bucket#2824, #condition#2830, #delta#2807, #start#2808, D, G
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
    Finch.@finch_kernel function kernel_0242278cf7904f81a2795ff3ee615b73(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 13
# arguments: #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#2832 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2837 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#2820, #G_L#2817, #bucket#2831, #condition#2837, #delta#2807, #start#2808, D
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
    Finch.@finch_kernel function kernel_1983f75cb7a6475585e967183016b0f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 14
# arguments: #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2833 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2836 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#2809, #G_H#2820, #G_L#2817, #bucket#2831, #condition#2836, #delta#2807, #hi#2835, #lo#2834, #start#2808, D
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
    Finch.@finch_kernel function kernel_f6989161eb1a44939bc761f14b5b78b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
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

# block kernel 15
# arguments: #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##D_frontier#2809_prev#2843 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2833 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2836 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#2817_nonfill#2867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_frontier#2809_prev#2843, ##G_L#2817_nonfill#2867, #D_frontier#2809, #D_reached#2810, #G_H#2820, #G_L#2817, #bucket#2831, #condition#2836, #delta#2807, #hi#2835, #lo#2834, #start#2808, D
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
    Finch.@finch_kernel function kernel_488d05b3aea445909473447c17cdb79a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v22,v23,v24,v25)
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

# block kernel 16
# arguments: ##D_frontier#2809_prev#2843 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2817_nonfill#2867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#2844 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#2868 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#2810_new#2865 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2810_merged#2866 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2833 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2836 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2809_prev#2843, ##G_L#2817_nonfill#2867, #D_frontier#2809, #D_reached#2810, #G_H#2820, #G_L#2817, #bucket#2831, #condition#2836, #delta#2807, #hi#2835, #lo#2834, #start#2808, D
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
    Finch.@finch_kernel function kernel_946f613251014c99a87521c9b0d9b43c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23,v32,v33,v34,v35,v38,v39)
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

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#2832 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2837 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_frontier#2809_prev#2845, #D_reached#2810, #G_H#2820, #G_L#2817, #bucket#2831, #condition#2837, #delta#2807, #start#2808, D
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
        v12 = 1
        v13 = 1
        v15 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_c524e67ba20c4627be5eb207d24ba663(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19,v20,v21)
        v8 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                if !isequal(ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf),Inf)
                    v8[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf)
                end
            end
        end
        v9 .= Inf
        for v24 = 1:v18
            for v25 = 1:v19
                if !isequal(v8[v25,v24],Inf)
                    for v26 = 1:v15
                        if !isequal((v8[v25,v24] + v3[v26,v25]),Inf)
                            v9[v26,v24] <<min>>= (v8[v25,v24] + v3[v26,v25])
                        end
                    end
                end
            end
        end
        for v27 = 1:v20
            for v28 = 1:v21
                v0[v28,v27] <<min>>= v9[v28,v27]
            end
        end
        v4[] += 1
        v10 .= 0
        for v29 = 1:v12
            for v30 = 1:v13
                v10[] += Finch.and((v0[v30,v29] >= (v5[] + (v4[] * v6[]))),!isequal(v0[v30,v29],Inf))
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v8,v9,v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 18
# arguments: #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2809_prev#2845 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2837 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2817_T#2882 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2817_T#2882_staged#3699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_frontier#2809_prev#2845, ##G_L#2817_T#2882, #D_reached#2810, #G_H#2820, #G_L#2817, #bucket#2831, #condition#2837, #delta#2807, #start#2808, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_4dc5a789fc9d4985be27db1ff789a9ac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v23,v24)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                if !isequal(v0[v26,v25],Inf)
                    v10[v25,v26] <<Finch.initwrite(Inf)>>= v0[v26,v25]
                end
            end
        end
        v9 .= Inf
        for v27 = 1:v23
            for v28 = 1:v24
                if !isequal(v10[v28,v27],Inf)
                    v9[v28,v27] <<Finch.initwrite(Inf)>>= v10[v28,v27]
                end
            end
        end
        return v1,v9,v2,v3,v0,v4,v5,v6,v7,v8
    end
end)

# block kernel 19
# arguments: #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2817_T#2882_stored#2884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2809_prev#2845 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2817_T#2882 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2817_stored#2885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2837 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2820_nonfill#2863 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2817_nonfill#2857 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ###G_L#2817_T#2882_stored#2884, ##D_frontier#2809_prev#2845, ##G_H#2820_nonfill#2863, ##G_L#2817_T#2882, ##G_L#2817_nonfill#2857, ##G_L#2817_stored#2885, #D_reached#2810, #G_H#2820, #G_L#2817, #bucket#2831, #condition#2837, #delta#2807, #start#2808, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_3d60eb6f3c6049fe816f2a8ec20a11b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v12 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                if !isequal(!isequal(v0[v31,v30],Inf),false)
                    v12[v31,v30] <<Finch.initwrite(false)>>= !isequal(v0[v31,v30],Inf)
                end
            end
        end
        v13 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                if !isequal(!isequal(v1[v33,v32],Inf),false)
                    v13[v33,v32] <<Finch.initwrite(false)>>= !isequal(v1[v33,v32],Inf)
                end
            end
        end
        return v2,v3,v12,v4,v13,v5,v6,v0,v1,v7,v8,v9,v10,v11
    end
end)

# block kernel 20
# arguments: #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2817_T#2882_stored#2884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2809_prev#2845 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2820_nonfill#2863 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2817_T#2882 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2817_nonfill#2857 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2817_stored#2885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2833 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2836 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#2817_T#2882_stored#2884, ##D_frontier#2809_prev#2845, ##G_H#2820_nonfill#2863, ##G_L#2817_T#2882, ##G_L#2817_nonfill#2857, ##G_L#2817_stored#2885, #D_frontier#2809, #D_reached#2810, #G_H#2820, #G_L#2817, #bucket#2831, #condition#2836, #delta#2807, #hi#2835, #lo#2834, #start#2808, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v19 = 1
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_17a58d385cf24d56b3af9b734cbf5162(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v34,v35)
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v15 .= Inf
        for v36 = 1:v18
            for v37 = 1:v19
                if !isequal(ifelse(Finch.and((v3[v37,v36] >= v13[]),(v3[v37,v36] < v14[])),v3[v37,v36],Inf),Inf)
                    v15[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v37,v36] >= v13[]),(v3[v37,v36] < v14[])),v3[v37,v36],Inf)
                end
            end
        end
        v16 .= 0
        for v38 = 1:v34
            for v39 = 1:v35
                v16[] += !isequal(v15[v39,v38],Inf)
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > 0)
        return v4,v5,v6,v7,v8,v9,v15,v10,v11,v12,v1,v17,v2,v14,v13,v0,v3
    end
end)

# block kernel 21
# arguments: #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2817_T#2882_stored#2884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2809_prev#2845 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2820_nonfill#2863 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2817_T#2882 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2817_nonfill#2857 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2817_stored#2885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2809_prev#2843 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###G_L#2817_T#2882_stored#2884, ##D_frontier#2809_prev#2843, ##D_frontier#2809_prev#2845, ##G_H#2820_nonfill#2863, ##G_L#2817_T#2882, ##G_L#2817_nonfill#2857, ##G_L#2817_stored#2885, #D_frontier#2809, #G_H#2820, #G_L#2817, #bucket#2831, #delta#2807, #hi#2835, #lo#2834, #start#2808, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
    Finch.@finch_kernel function kernel_41a4865062e1456dbb6b6097a7280727(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                if !isequal(v0[v35,v34],Inf)
                    v15[v35,v34] <<Finch.initwrite(Inf)>>= v0[v35,v34]
                end
            end
        end
        return v1,v15,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 22
# arguments: #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2817_T#2882 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2809_stored#2883 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2817_T#2882_stored#2884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2817_stored#2885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2809_prev#2843 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2809_prev#2845 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2820_nonfill#2863 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2817_nonfill#2857 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2888 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#2817_T#2882_stored#2884, ##D_frontier#2809_prev#2843, ##D_frontier#2809_prev#2845, ##G_H#2820_nonfill#2863, ##G_L#2817_T#2882, ##G_L#2817_nonfill#2857, ##G_L#2817_stored#2885, #D_frontier#2809, #G_H#2820, #G_L#2817, #bucket#2831, #delta#2807, #hi#2835, #lo#2834, #push_pull_condition#2888, #start#2808, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5970cc03c1da4739a65cd53cfa5b0c3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v18 .= 0.0
        v18[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= (v17[] <= v18[])
        return v3,v6,v7,v8,v1,v9,v5,v0,v10,v4,v11,v12,v13,v14,v19,v15,v16
    end
end)

# block kernel 23
# arguments: #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2817_T#2882 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2817_T#2882_stored#2884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2809_prev#2843 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2809_prev#2845 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2820_nonfill#2863 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2817_nonfill#2857 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2817_stored#2885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#4044 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ###G_L#2817_T#2882_stored#2884, ##D_frontier#2809_prev#2843, ##D_frontier#2809_prev#2845, ##G_H#2820_nonfill#2863, ##G_L#2817_T#2882, ##G_L#2817_nonfill#2857, ##G_L#2817_stored#2885, #D_reached#2810, #G_H#2820, #G_L#2817, #bucket#2831, #delta#2807, #hi#2835, #lo#2834, #start#2808, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.ShortCircuitScalar{Inf, Float64}()
        v18 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_5c8cdb883e1047169b01b6c188672755(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= Inf
        for v38 = 1:v18
            for v39 = 1:v20
                v17 .= Inf
                for v40 = 1:v19
                    v17[] <<min>>= (v0[Finch.follow(v40),v38] + v1[v40,v39])
                end
                if !isequal(v17[],Inf)
                    v16[v39,v38] <<min>>= v17[]
                end
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v16,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 24
# arguments: #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2817_T#2882_stored#2884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2809_prev#2843 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2809_prev#2845 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2820_nonfill#2863 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2817_T#2882 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2817_nonfill#2857 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2817_stored#2885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###G_L#2817_T#2882_stored#2884, ##D_frontier#2809_prev#2843, ##D_frontier#2809_prev#2845, ##G_H#2820_nonfill#2863, ##G_L#2817_T#2882, ##G_L#2817_nonfill#2857, ##G_L#2817_stored#2885, #D_reached#2810, #G_H#2820, #G_L#2817, #bucket#2831, #delta#2807, #hi#2835, #lo#2834, #start#2808, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v20 = 1
    Finch.@finch_kernel function kernel_f4cd78b2f8ea444791bce6c8a4f44384(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(v0[v38,v37],Inf)
                    for v39 = 1:v20
                        if !isequal((v0[v38,v37] + v1[v39,v38]),Inf)
                            v16[v39,v37] <<min>>= (v0[v38,v37] + v1[v39,v38])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v16,v9,v1,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 25
# arguments: #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2817_T#2882_stored#2884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2809_prev#2843 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_frontier#2809_prev#2845 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2820_nonfill#2863 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2817_T#2882 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2817_nonfill#2857 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2817_stored#2885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2833 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2836 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#2817_T#2882_stored#2884, ##D_frontier#2809_prev#2843, ##D_frontier#2809_prev#2845, ##G_H#2820_nonfill#2863, ##G_L#2817_T#2882, ##G_L#2817_nonfill#2857, ##G_L#2817_stored#2885, #D_frontier#2809, #D_reached#2810, #G_H#2820, #G_L#2817, #bucket#2831, #condition#2836, #delta#2807, #hi#2835, #lo#2834, #start#2808, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_4b388e62031d447b9f34404d81f481c5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v37,v38)
        v16 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                if !isequal(ifelse(Finch.and(Finch.and((v0[v40,v39] >= v1[]),(v0[v40,v39] < v2[])),!isequal(min(v0[v40,v39],v3[v40,v39]),v3[v40,v39])),v0[v40,v39],Inf),Inf)
                    v16[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v0[v40,v39] >= v1[]),(v0[v40,v39] < v2[])),!isequal(min(v0[v40,v39],v3[v40,v39]),v3[v40,v39])),v0[v40,v39],Inf)
                end
            end
        end
        for v41 = 1:v19
            for v42 = 1:v20
                v3[v42,v41] <<min>>= v0[v42,v41]
            end
        end
        v17 .= 0
        for v43 = 1:v37
            for v44 = 1:v38
                v17[] += !isequal(v16[v44,v43],Inf)
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v17[] > 0)
        return v4,v5,v6,v7,v8,v9,v10,v16,v0,v11,v12,v13,v18,v14,v2,v1,v15,v3
    end
end)

# block kernel 26
# arguments: ##D_frontier#2809_prev#2843 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2817_nonfill#2857 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #lo#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###G_L#2817_T#2882_stored#2884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2809_prev#2845 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2820_nonfill#2863 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2817_T#2882 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2817_stored#2885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#2844 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#2858 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#2810_new#2855 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2810_merged#2856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#2833 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2836 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#2817_T#2882_stored#2884, ##D_frontier#2809_prev#2843, ##D_frontier#2809_prev#2845, ##G_H#2820_nonfill#2863, ##G_L#2817_T#2882, ##G_L#2817_nonfill#2857, ##G_L#2817_stored#2885, #D_frontier#2809, #D_reached#2810, #G_H#2820, #G_L#2817, #bucket#2831, #condition#2836, #delta#2807, #hi#2835, #lo#2834, #start#2808, D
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
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v24 = 1
        v25 = 1
        v26 = 1
        v28 = 1
        v43 = 1
        v44 = 1
        v45 = 1
        v46 = 1
        v49 = 1
        v50 = 1
    Finch.@finch_kernel function kernel_2a0dd8c33df142d2b69f1c72a6af8457(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28,v43,v44,v45,v46,v49,v50)
        v17 .= false
        for v51 = 1:v23
            for v52 = 1:v24
                if !isequal(!isequal(v0[v52,v51],v1[v52,v51]),false)
                    v17[v52,v51] <<Finch.initwrite(false)>>= !isequal(v0[v52,v51],v1[v52,v51])
                end
            end
        end
        for v53 = 1:v43
            for v54 = 1:v44
                if v17[v54,v53]
                    v0[v54,v53] := v1[v54,v53]
                end
            end
        end
        v18 .= false
        for v55 = 1:v43
            for v56 = 1:v44
                if !isequal(v17[v56,v55],false)
                    for v57 = 1:v28
                        if !isequal(Finch.and(v17[v56,v55],v2[v57,v56]),false)
                            v18[v57,v55] |= Finch.and(v17[v56,v55],v2[v57,v56])
                        end
                    end
                end
            end
        end
        v19 .= Inf
        for v58 = 1:v45
            for v59 = 1:v26
                if !isequal(v1[v59,v58],Inf)
                    for v60 = 1:v46
                        if !isequal((ifelse(v18[Finch.follow(v60),v58],0,Inf) + v1[v59,v58] + v3[v60,v59]),Inf)
                            v19[v60,v58] <<min>>= (ifelse(v18[Finch.follow(v60),v58],0,Inf) + v1[v59,v58] + v3[v60,v59])
                        end
                    end
                end
            end
        end
        v20 .= Inf
        for v61 = 1:v45
            for v62 = 1:v46
                if !isequal(ifelse(v18[v62,v61],v19[v62,v61],v4[v62,v61]),Inf)
                    v20[v62,v61] <<Finch.initwrite(Inf)>>= ifelse(v18[v62,v61],v19[v62,v61],v4[v62,v61])
                end
            end
        end
        v1 .= Inf
        for v63 = 1:v49
            for v64 = 1:v50
                if !isequal(ifelse(Finch.and(Finch.and((v20[v64,v63] >= v5[]),(v20[v64,v63] < v6[])),!isequal(min(v20[v64,v63],v7[v64,v63]),v7[v64,v63])),v20[v64,v63],Inf),Inf)
                    v1[v64,v63] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v20[v64,v63] >= v5[]),(v20[v64,v63] < v6[])),!isequal(min(v20[v64,v63],v7[v64,v63]),v7[v64,v63])),v20[v64,v63],Inf)
                end
            end
        end
        for v65 = 1:v49
            for v66 = 1:v50
                v7[v66,v65] <<min>>= v20[v66,v65]
            end
        end
        v21 .= 0
        for v67 = 1:v25
            for v68 = 1:v26
                v21[] += !isequal(v1[v68,v67],Inf)
            end
        end
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= (v21[] > 0)
        return v8,v0,v9,v10,v11,v2,v12,v1,v20,v13,v3,v14,v22,v15,v6,v5,v16,v7
    end
end)

# block kernel 27
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#2834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#2835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_frontier#2809_prev#2845 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_H#2820_nonfill#2863 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_H#2820 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached#2810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#2831 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#2808 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#2807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###G_L#2817_T#2882_stored#2884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#2817_T#2882 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#2817_nonfill#2857 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_L#2817_stored#2885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#2817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#2809 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#2846 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active_result#2864 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#2810_new#2861 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#2810_merged#2862 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#2832 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#2837 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###G_L#2817_T#2882_stored#2884, ##D_frontier#2809_prev#2845, ##G_H#2820_nonfill#2863, ##G_L#2817_T#2882, ##G_L#2817_nonfill#2857, ##G_L#2817_stored#2885, #D_reached#2810, #G_H#2820, #G_L#2817, #bucket#2831, #condition#2837, #delta#2807, #start#2808, D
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
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = 1
        v23 = 1
        v24 = 1
        v25 = 1
        v27 = 1
        v39 = 1
        v40 = 1
        v41 = 1
        v42 = 1
        v43 = 1
        v46 = 1
        v47 = 1
    Finch.@finch_kernel function kernel_9daa846e1c644a42a12c4396bf52df7c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27,v39,v40,v41,v42,v43,v46,v47)
        v15 .= Inf
        for v48 = 1:v22
            for v49 = 1:v23
                if !isequal(ifelse(Finch.and((v0[v49,v48] >= v1[]),(v0[v49,v48] < v2[])),v0[v49,v48],Inf),Inf)
                    v15[v49,v48] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v49,v48] >= v1[]),(v0[v49,v48] < v2[])),v0[v49,v48],Inf)
                end
            end
        end
        v16 .= false
        for v50 = 1:v24
            for v51 = 1:v25
                if !isequal(!isequal(v3[v51,v50],v15[v51,v50]),false)
                    v16[v51,v50] <<Finch.initwrite(false)>>= !isequal(v3[v51,v50],v15[v51,v50])
                end
            end
        end
        for v52 = 1:v40
            for v53 = 1:v41
                if v16[v53,v52]
                    v3[v53,v52] := v15[v53,v52]
                end
            end
        end
        v17 .= false
        for v54 = 1:v40
            for v55 = 1:v41
                if !isequal(v16[v55,v54],false)
                    for v56 = 1:v27
                        if !isequal(Finch.and(v16[v55,v54],v4[v56,v55]),false)
                            v17[v56,v54] |= Finch.and(v16[v55,v54],v4[v56,v55])
                        end
                    end
                end
            end
        end
        v18 .= Inf
        for v57 = 1:v42
            for v58 = 1:v39
                if !isequal(v15[v58,v57],Inf)
                    for v59 = 1:v43
                        if !isequal((ifelse(v17[Finch.follow(v59),v57],0,Inf) + v15[v58,v57] + v5[v59,v58]),Inf)
                            v18[v59,v57] <<min>>= (ifelse(v17[Finch.follow(v59),v57],0,Inf) + v15[v58,v57] + v5[v59,v58])
                        end
                    end
                end
            end
        end
        v19 .= Inf
        for v60 = 1:v42
            for v61 = 1:v43
                if !isequal(ifelse(v17[v61,v60],v18[v61,v60],v6[v61,v60]),Inf)
                    v19[v61,v60] <<Finch.initwrite(Inf)>>= ifelse(v17[v61,v60],v18[v61,v60],v6[v61,v60])
                end
            end
        end
        for v62 = 1:v46
            for v63 = 1:v47
                v0[v63,v62] <<min>>= v19[v63,v62]
            end
        end
        v7[] += 1
        v20 .= 0
        for v64 = 1:v22
            for v65 = 1:v23
                v20[] += Finch.and((v0[v65,v64] >= (v8[] + (v7[] * v9[]))),!isequal(v0[v65,v64],Inf))
            end
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > 0)
        return v10,v3,v4,v11,v12,v13,v19,v5,v14,v7,v21,v9,v8,v0
    end
end)

# block kernel 28
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#2918, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_811afbb4d7a947cfaea8ab7fe69ef7fd(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 29
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#2847, D, D_new, G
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
    Finch.@finch_kernel function kernel_3ccee0ff4b184074a63ccac849f05f70(v0,v1,v2,v3,v4,v5,v7,v10,v11)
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

# block kernel 30
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#2889 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2889_staged#4340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#2847, #G_T#2889, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_8125e653798f41c8b93159416386d7c3(v0,v1,v2,v3,v4,v5,v6,v7,v16,v17)
        v5 .= Inf
        for v18 = 1:v6
            for v19 = 1:v7
                if !isequal(v0[v19,v18],Inf)
                    v5[v18,v19] <<Finch.initwrite(Inf)>>= v0[v19,v18]
                end
            end
        end
        v4 .= Inf
        for v20 = 1:v16
            for v21 = 1:v17
                if !isequal(v5[v21,v20],Inf)
                    v4[v21,v20] <<Finch.initwrite(Inf)>>= v5[v21,v20]
                end
            end
        end
        return v1,v4,v2,v3,v0
    end
end)

# block kernel 31
# arguments: ##G_T#2889_stored#2891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#2847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#2889 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#2905 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2889_stored#2891, #D_prev#2847, #G_T#2889, #G_stored#2892, #changed#2905, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8815b5adb2574f10bcf98e93d8e14e5e(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v7,v4,v5,v6
    end
end)

# block kernel 32
# arguments: #D_prev#2847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2889_stored#2891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2889 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#2847_prev#2906 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#2914 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#2848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#2847_prev#2906, ##G_T#2889_stored#2891, #D_new_prev#2914, #D_prev#2847, #G_T#2889, #G_stored#2892, #active#2848, D, G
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
    Finch.@finch_kernel function kernel_593b32bce78341188495fe7d3fccaaad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v24,v25)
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

# block kernel 33
# arguments: #active#2848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#2889 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#2848_stored#2890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#2889_stored#2891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#2847_prev#2906 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#2914 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#2893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#2894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#2895 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#2847_prev#2906, ##G_T#2889_stored#2891, #D_new_prev#2914, #D_prev#2847, #G_T#2889, #G_stored#2892, #active#2848, #push_pull_condition#2895, D, G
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
    Finch.@finch_kernel function kernel_ecf94fd6cc184c52a9fb5d5b76309174(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v10[] <= v11[])
        return v6,v3,v7,v8,v1,v5,v0,v12,v9,v4
    end
end)

# block kernel 34
# arguments: #active#2848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#2889 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#2847_prev#2906 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2889_stored#2891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#2914 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#4479 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#2847_prev#2906, ##G_T#2889_stored#2891, #D_new_prev#2914, #D_prev#2847, #G_T#2889, #G_stored#2892, D, D_new, G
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
    Finch.@finch_kernel function kernel_93e50e9caa154cfa987602ccbd69fccb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 35
# arguments: #active#2848 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#2847_prev#2906 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2889_stored#2891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#2914 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#2889 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#2847_prev#2906, ##G_T#2889_stored#2891, #D_new_prev#2914, #D_prev#2847, #G_T#2889, #G_stored#2892, D, D_new, G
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
    Finch.@finch_kernel function kernel_9d2c431c8358402da66f8418a62e9866(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

# block kernel 36
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#2847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#2847_prev#2906 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#2914 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#2889_stored#2891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#2889 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#2892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#2847_changed#2909 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#2913 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#2917 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#2905 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#2889_stored#2891, #D_prev#2847, #G_T#2889, #G_stored#2892, #changed#2905, D, D_new, G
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
    Finch.@finch_kernel function kernel_ac9e8cd032ce41dbbee2fc5f81dbe13b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(Inf, fill(Float64(Inf), 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))
glam_alloc_9(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1, 1)))
glam_alloc_10(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_10 = glam_pool(typeof(glam_alloc_10(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_2839, _condition_2840, _total_2811, _count_2812, _delta_2807, _start_2808, _ok_2823, _condition_2838, _bucket_2824, _remaining_2825, _condition_2830, __G_T_2875_found_2896, _G_T_2875, __G_T_2875_staged_3049, _G_stored_2878, __G_T_2875_stored_2877, _G_nonfill_2851, _lo_2827, _hi_2828, _D_frontier_2809, _count_2826, _condition_2829, __D_frontier_2809_prev_2841, __D_frontier_2809_stored_2876, _push_pull_cost_2879, _push_pull_cost_2880, _push_pull_condition_2881, _D_reached_2810, _short_circuit_3268, _active_2842, _active_result_2852, __D_reached_2810_new_2849, __D_reached_2810_merged_2850, _G_L_2817, _G_H_2820, _bucket_2831, _remaining_2832, _condition_2837, _lo_2834, _hi_2835, _count_2833, _condition_2836, __D_frontier_2809_prev_2843, __G_L_2817_nonfill_2867, _active_2844, _active_result_2868, __D_reached_2810_new_2865, __D_reached_2810_merged_2866, __D_frontier_2809_prev_2845, ___G_L_2817_T_2882_found_2899, __G_L_2817_T_2882, ___G_L_2817_T_2882_staged_3699, __G_L_2817_stored_2885, ___G_L_2817_T_2882_stored_2884, __G_H_2820_nonfill_2863, __G_L_2817_nonfill_2857, __D_frontier_2809_stored_2883, _push_pull_cost_2886, _push_pull_cost_2887, _push_pull_condition_2888, _short_circuit_4044, _active_result_2858, __D_reached_2810_new_2855, __D_reached_2810_merged_2856, _active_2846, _active_result_2864, __D_reached_2810_new_2861, __D_reached_2810_merged_2862, _changed_2918, _D_prev_2847, D_new, __G_T_2889_found_2902, _G_T_2889, __G_T_2889_staged_4340, _G_stored_2892, __G_T_2889_stored_2891, _changed_2905, __D_prev_2847_prev_2906, _D_new_prev_2914, _active_2848, __active_2848_stored_2890, _push_pull_cost_2893, _push_pull_cost_2894, _push_pull_condition_2895, _short_circuit_4479, __D_prev_2847_changed_2909, _D_changed_2913, _D_new_changed_2917
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_2839 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_2840 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_2840, D, G, ) = kernel_aee8f65b2ca24b13a56a8f598d1c0d29(S, G, D, _ok_2839, _condition_2840, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_2839 = glam_release!(_ok_2839, glam_args)
    if _condition_2840[]
        _condition_2840 = glam_release!(_condition_2840, glam_args)
        _total_2811 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _count_2812 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _delta_2807 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_2808 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _ok_2823 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_2838 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_2838, _delta_2807, _start_2808, D, G, ) = kernel_70d8f4015c58459e99bad93802bee7cb(G, D, _total_2811, _count_2812, _delta_2807, _start_2808, _ok_2823, _condition_2838, finch_size(G, 0), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1))
        _count_2812 = glam_release!(_count_2812, glam_args)
        _ok_2823 = glam_release!(_ok_2823, glam_args)
        _total_2811 = glam_release!(_total_2811, glam_args)
        if _condition_2838[]
            _condition_2838 = glam_release!(_condition_2838, glam_args)
            _bucket_2824 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_2825 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_2830 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_2824, _condition_2830, _delta_2807, _start_2808, D, G, ) = kernel_09948ee996dd4932bc6f272448214445(_delta_2807, _start_2808, D, G, _bucket_2824, _remaining_2825, _condition_2830)
            _remaining_2825 = glam_release!(_remaining_2825, glam_args)
            __G_T_2875_found_2896 = glam_has_transpose(G, (1, 0,))
            if __G_T_2875_found_2896[]
                __G_T_2875_found_2896 = glam_release!(__G_T_2875_found_2896, glam_args)
                _G_T_2875 = glam_transpose(G, (1, 0,))
            else
                __G_T_2875_found_2896 = glam_release!(__G_T_2875_found_2896, glam_args)
                _G_T_2875 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_2875_staged_3049 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 1), finch_size(G, 0), ))
                (_G_T_2875, _bucket_2824, _condition_2830, _delta_2807, _start_2808, D, G, ) = kernel_a50836bd57364fbf83f0f001eb2941c6(G, _bucket_2824, _condition_2830, _delta_2807, _start_2808, D, _G_T_2875, __G_T_2875_staged_3049, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_2875_staged_3049, 0), finch_size(__G_T_2875_staged_3049, 1))
                __G_T_2875_staged_3049 = glam_release!(__G_T_2875_staged_3049, glam_args)
            end
            _G_stored_2878 = glam_dimension_size(G, 1)
            __G_T_2875_stored_2877 = glam_dimension_size(_G_T_2875, 1)
            _G_nonfill_2851 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 0), finch_size(G, 1), ))
            (__G_T_2875_stored_2877, _G_T_2875, _G_nonfill_2851, _G_stored_2878, _bucket_2824, _condition_2830, _delta_2807, _start_2808, D, G, ) = kernel_210cb89cee16499aa6a6f2caf68025ce(G, __G_T_2875_stored_2877, _G_T_2875, _G_stored_2878, _bucket_2824, _condition_2830, _delta_2807, _start_2808, D, _G_nonfill_2851, finch_size(G, 0), finch_size(G, 1))
            while _condition_2830[]
                _condition_2830 = glam_release!(_condition_2830, glam_args)
                _lo_2827 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_2828 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_2809 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _count_2826 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_2829 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2875_stored_2877, _D_frontier_2809, _G_T_2875, _G_nonfill_2851, _G_stored_2878, _bucket_2824, _condition_2829, _delta_2807, _hi_2828, _lo_2827, _start_2808, D, G, ) = kernel_af1ddf979f3b4a80bd1b3aa0d5391e40(_start_2808, _bucket_2824, _delta_2807, D, __G_T_2875_stored_2877, _G_T_2875, _G_nonfill_2851, _G_stored_2878, G, _lo_2827, _hi_2828, _D_frontier_2809, _count_2826, _condition_2829, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1))
                _count_2826 = glam_release!(_count_2826, glam_args)
                while _condition_2829[]
                    _condition_2829 = glam_release!(_condition_2829, glam_args)
                    __D_frontier_2809_prev_2841 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1), ))
                    (__D_frontier_2809_prev_2841, __G_T_2875_stored_2877, _D_frontier_2809, _G_T_2875, _G_nonfill_2851, _G_stored_2878, _bucket_2824, _delta_2807, _hi_2828, _lo_2827, _start_2808, D, G, ) = kernel_4d16751ef2224affa1f3aebc6683f114(_D_frontier_2809, __G_T_2875_stored_2877, _G_T_2875, _G_nonfill_2851, _G_stored_2878, _bucket_2824, _delta_2807, _hi_2828, _lo_2827, _start_2808, D, G, __D_frontier_2809_prev_2841, finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1))
                    __D_frontier_2809_stored_2876 = glam_dimension_size(_D_frontier_2809, 1)
                    _push_pull_cost_2879 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_2880 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_2881 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2809_prev_2841, __G_T_2875_stored_2877, _D_frontier_2809, _G_T_2875, _G_nonfill_2851, _G_stored_2878, _bucket_2824, _delta_2807, _hi_2828, _lo_2827, _push_pull_condition_2881, _start_2808, D, G, ) = kernel_208600bdde584c2e9888120f30dfd086(_D_frontier_2809, _G_T_2875, __D_frontier_2809_stored_2876, __G_T_2875_stored_2877, G, _G_stored_2878, __D_frontier_2809_prev_2841, _G_nonfill_2851, _bucket_2824, _delta_2807, _hi_2828, _lo_2827, _start_2808, D, _push_pull_cost_2879, _push_pull_cost_2880, _push_pull_condition_2881)
                    __D_frontier_2809_stored_2876 = glam_release!(__D_frontier_2809_stored_2876, glam_args)
                    _push_pull_cost_2879 = glam_release!(_push_pull_cost_2879, glam_args)
                    _push_pull_cost_2880 = glam_release!(_push_pull_cost_2880, glam_args)
                    if _push_pull_condition_2881[]
                        _push_pull_condition_2881 = glam_release!(_push_pull_condition_2881, glam_args)
                        _D_reached_2810 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_2809, 0), finch_size(_G_T_2875, 0), ))
                        _short_circuit_3268 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_frontier_2809_prev_2841, __G_T_2875_stored_2877, _D_reached_2810, _G_T_2875, _G_nonfill_2851, _G_stored_2878, _bucket_2824, _delta_2807, _hi_2828, _lo_2827, _start_2808, D, G, ) = kernel_cf352bdb6b904e1c923476671806663c(_D_frontier_2809, _G_T_2875, __D_frontier_2809_prev_2841, __G_T_2875_stored_2877, _G_nonfill_2851, _G_stored_2878, _bucket_2824, _delta_2807, _hi_2828, _lo_2827, _start_2808, D, G, _D_reached_2810, _short_circuit_3268, finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1), finch_size(_G_T_2875, 0))
                        _D_frontier_2809 = glam_release!(_D_frontier_2809, glam_args)
                        _short_circuit_3268 = glam_release!(_short_circuit_3268, glam_args)
                    else
                        _push_pull_condition_2881 = glam_release!(_push_pull_condition_2881, glam_args)
                        _D_reached_2810 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_2809, 0), finch_size(G, 1), ))
                        (__D_frontier_2809_prev_2841, __G_T_2875_stored_2877, _D_reached_2810, _G_T_2875, _G_nonfill_2851, _G_stored_2878, _bucket_2824, _delta_2807, _hi_2828, _lo_2827, _start_2808, D, G, ) = kernel_c446976f014b43eabb852580d5cd8493(_D_frontier_2809, G, __D_frontier_2809_prev_2841, __G_T_2875_stored_2877, _G_T_2875, _G_nonfill_2851, _G_stored_2878, _bucket_2824, _delta_2807, _hi_2828, _lo_2827, _start_2808, D, _D_reached_2810, finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1), finch_size(G, 1))
                        _D_frontier_2809 = glam_release!(_D_frontier_2809, glam_args)
                    end
                    _D_frontier_2809 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_reached_2810, 0), finch_size(_D_reached_2810, 1), ))
                    _count_2826 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_2829 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_frontier_2809_prev_2841, __G_T_2875_stored_2877, _D_frontier_2809, _D_reached_2810, _G_T_2875, _G_nonfill_2851, _G_stored_2878, _bucket_2824, _condition_2829, _delta_2807, _hi_2828, _lo_2827, _start_2808, D, G, ) = kernel_3458ecfc8d4b47d4ab037612abdc1218(_D_reached_2810, _lo_2827, _hi_2828, D, __D_frontier_2809_prev_2841, __G_T_2875_stored_2877, _G_T_2875, _G_nonfill_2851, _G_stored_2878, _bucket_2824, _delta_2807, _start_2808, G, _D_frontier_2809, _count_2826, _condition_2829, finch_size(_D_reached_2810, 0), finch_size(_D_reached_2810, 1), finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1))
                    _count_2826 = glam_release!(_count_2826, glam_args)
                    while _condition_2829[]
                        _condition_2829 = glam_release!(_condition_2829, glam_args)
                        _active_2842 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_2809_prev_2841, 0), finch_size(__D_frontier_2809_prev_2841, 1), ))
                        _active_result_2852 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_2809_prev_2841, 0), finch_size(__D_frontier_2809_prev_2841, 1), ))
                        __D_reached_2810_new_2849 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_2809_prev_2841, 0), finch_size(__D_frontier_2809_prev_2841, 1), ))
                        __D_reached_2810_merged_2850 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_2809_prev_2841, 0), finch_size(__D_frontier_2809_prev_2841, 1), ))
                        _count_2826 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_2829 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_2810, glam_args)
                        (__D_frontier_2809_prev_2841, __G_T_2875_stored_2877, _D_frontier_2809, _D_reached_2810, _G_T_2875, _G_nonfill_2851, _G_stored_2878, _bucket_2824, _condition_2829, _delta_2807, _hi_2828, _lo_2827, _start_2808, D, G, ) = kernel_438377ea4515491d815caa1de71da749(__D_frontier_2809_prev_2841, _D_frontier_2809, _G_nonfill_2851, G, _D_reached_2810, _lo_2827, _hi_2828, D, __G_T_2875_stored_2877, _G_T_2875, _G_stored_2878, _bucket_2824, _delta_2807, _start_2808, _active_2842, _active_result_2852, __D_reached_2810_new_2849, __D_reached_2810_merged_2850, _count_2826, _condition_2829, finch_size(__D_frontier_2809_prev_2841, 0), finch_size(__D_frontier_2809_prev_2841, 1), finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1), finch_size(_G_nonfill_2851, 1), finch_size(_active_2842, 0), finch_size(_active_2842, 1), finch_size(_active_result_2852, 0), finch_size(_active_result_2852, 1), finch_size(__D_reached_2810_merged_2850, 0), finch_size(__D_reached_2810_merged_2850, 1))
                        __D_reached_2810_new_2849 = glam_release!(__D_reached_2810_new_2849, glam_args)
                        _active_2842 = glam_release!(_active_2842, glam_args)
                        _active_result_2852 = glam_release!(_active_result_2852, glam_args)
                        _count_2826 = glam_release!(_count_2826, glam_args)
                    end
                    _condition_2829 = glam_release!(_condition_2829, glam_args)
                    break
                end
                _condition_2829 = glam_release!(_condition_2829, glam_args)
                _remaining_2825 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_2830 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2875_stored_2877, _G_T_2875, _G_nonfill_2851, _G_stored_2878, _bucket_2824, _condition_2830, _delta_2807, _start_2808, D, G, ) = kernel_0242278cf7904f81a2795ff3ee615b73(_bucket_2824, D, _start_2808, _delta_2807, __G_T_2875_stored_2877, _G_T_2875, _G_nonfill_2851, _G_stored_2878, G, _remaining_2825, _condition_2830, finch_size(D, 0), finch_size(D, 1))
                _D_frontier_2809 = glam_release!(_D_frontier_2809, glam_args)
                _hi_2828 = glam_release!(_hi_2828, glam_args)
                _lo_2827 = glam_release!(_lo_2827, glam_args)
                _remaining_2825 = glam_release!(_remaining_2825, glam_args)
            end
            _condition_2830 = glam_release!(_condition_2830, glam_args)
            __G_T_2875_stored_2877 = glam_release!(__G_T_2875_stored_2877, glam_args)
            _G_T_2875 = glam_release!(_G_T_2875, glam_args)
            _G_nonfill_2851 = glam_release!(_G_nonfill_2851, glam_args)
            _G_stored_2878 = glam_release!(_G_stored_2878, glam_args)
            _bucket_2824 = glam_release!(_bucket_2824, glam_args)
            _delta_2807 = glam_release!(_delta_2807, glam_args)
            _start_2808 = glam_release!(_start_2808, glam_args)
        else
            _condition_2838 = glam_release!(_condition_2838, glam_args)
            _G_L_2817 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_2820 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_2831 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_2832 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_2837 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_2820, _G_L_2817, _bucket_2831, _condition_2837, _delta_2807, _start_2808, D, ) = kernel_1983f75cb7a6475585e967183016b0f7(_delta_2807, G, _start_2808, D, _G_L_2817, _G_H_2820, _bucket_2831, _remaining_2832, _condition_2837, finch_size(G, 0), finch_size(G, 1))
            _remaining_2832 = glam_release!(_remaining_2832, glam_args)
            while _condition_2837[]
                _condition_2837 = glam_release!(_condition_2837, glam_args)
                _lo_2834 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_2835 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_2809 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _count_2833 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_2836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_2809, _G_H_2820, _G_L_2817, _bucket_2831, _condition_2836, _delta_2807, _hi_2835, _lo_2834, _start_2808, D, ) = kernel_f6989161eb1a44939bc761f14b5b78b3(_start_2808, _bucket_2831, _delta_2807, D, _G_H_2820, _G_L_2817, _lo_2834, _hi_2835, _D_frontier_2809, _count_2833, _condition_2836, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1))
                _count_2833 = glam_release!(_count_2833, glam_args)
                while _condition_2836[]
                    _condition_2836 = glam_release!(_condition_2836, glam_args)
                    __D_frontier_2809_prev_2843 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1), ))
                    _D_reached_2810 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1), ))
                    _count_2833 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_2836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __G_L_2817_nonfill_2867 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_2817, 0), finch_size(_D_frontier_2809, 1), ))
                    __D_frontier_2809_prev_2843, _D_frontier_2809 = _D_frontier_2809, __D_frontier_2809_prev_2843
                    (__D_frontier_2809_prev_2843, __G_L_2817_nonfill_2867, _D_frontier_2809, _D_reached_2810, _G_H_2820, _G_L_2817, _bucket_2831, _condition_2836, _delta_2807, _hi_2835, _lo_2834, _start_2808, D, ) = kernel_488d05b3aea445909473447c17cdb79a(_D_frontier_2809, _G_L_2817, _lo_2834, _hi_2835, D, _G_H_2820, _bucket_2831, _delta_2807, _start_2808, __D_frontier_2809_prev_2843, _D_reached_2810, _count_2833, _condition_2836, __G_L_2817_nonfill_2867, finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1), finch_size(_G_L_2817, 0), finch_size(_G_L_2817, 1), finch_size(__D_frontier_2809_prev_2843, 0), finch_size(__D_frontier_2809_prev_2843, 1), finch_size(_D_reached_2810, 0), finch_size(_D_reached_2810, 1))
                    _count_2833 = glam_release!(_count_2833, glam_args)
                    while _condition_2836[]
                        _condition_2836 = glam_release!(_condition_2836, glam_args)
                        _active_2844 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_2809_prev_2843, 0), finch_size(__D_frontier_2809_prev_2843, 1), ))
                        _active_result_2868 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_2809_prev_2843, 0), finch_size(__D_frontier_2809_prev_2843, 1), ))
                        __D_reached_2810_new_2865 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_2809_prev_2843, 0), finch_size(__D_frontier_2809_prev_2843, 1), ))
                        __D_reached_2810_merged_2866 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_2809_prev_2843, 0), finch_size(__D_frontier_2809_prev_2843, 1), ))
                        _count_2833 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_2836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        glam_release!(_D_reached_2810, glam_args)
                        (__D_frontier_2809_prev_2843, __G_L_2817_nonfill_2867, _D_frontier_2809, _D_reached_2810, _G_H_2820, _G_L_2817, _bucket_2831, _condition_2836, _delta_2807, _hi_2835, _lo_2834, _start_2808, D, ) = kernel_946f613251014c99a87521c9b0d9b43c(__D_frontier_2809_prev_2843, _D_frontier_2809, __G_L_2817_nonfill_2867, _G_L_2817, _D_reached_2810, _lo_2834, _hi_2835, D, _G_H_2820, _bucket_2831, _delta_2807, _start_2808, _active_2844, _active_result_2868, __D_reached_2810_new_2865, __D_reached_2810_merged_2866, _count_2833, _condition_2836, finch_size(__D_frontier_2809_prev_2843, 0), finch_size(__D_frontier_2809_prev_2843, 1), finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1), finch_size(__G_L_2817_nonfill_2867, 1), finch_size(_active_2844, 0), finch_size(_active_2844, 1), finch_size(_active_result_2868, 0), finch_size(_active_result_2868, 1), finch_size(__D_reached_2810_merged_2866, 0), finch_size(__D_reached_2810_merged_2866, 1))
                        __D_reached_2810_new_2865 = glam_release!(__D_reached_2810_new_2865, glam_args)
                        _active_2844 = glam_release!(_active_2844, glam_args)
                        _active_result_2868 = glam_release!(_active_result_2868, glam_args)
                        _count_2833 = glam_release!(_count_2833, glam_args)
                    end
                    _condition_2836 = glam_release!(_condition_2836, glam_args)
                    break
                end
                _condition_2836 = glam_release!(_condition_2836, glam_args)
                _D_frontier_2809 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_2810 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_2832 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_2837 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_frontier_2809_prev_2845, _D_reached_2810, _G_H_2820, _G_L_2817, _bucket_2831, _condition_2837, _delta_2807, _start_2808, D, ) = kernel_c524e67ba20c4627be5eb207d24ba663(D, _lo_2834, _hi_2835, _G_H_2820, _bucket_2831, _start_2808, _delta_2807, _G_L_2817, _D_frontier_2809, _D_reached_2810, _remaining_2832, _condition_2837, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_2820, 1), finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1), finch_size(_D_reached_2810, 0), finch_size(_D_reached_2810, 1))
                _hi_2835 = glam_release!(_hi_2835, glam_args)
                _lo_2834 = glam_release!(_lo_2834, glam_args)
                _remaining_2832 = glam_release!(_remaining_2832, glam_args)
                ___G_L_2817_T_2882_found_2899 = glam_has_transpose(_G_L_2817, (1, 0,))
                if ___G_L_2817_T_2882_found_2899[]
                    ___G_L_2817_T_2882_found_2899 = glam_release!(___G_L_2817_T_2882_found_2899, glam_args)
                    __G_L_2817_T_2882 = glam_transpose(_G_L_2817, (1, 0,))
                else
                    ___G_L_2817_T_2882_found_2899 = glam_release!(___G_L_2817_T_2882_found_2899, glam_args)
                    __G_L_2817_T_2882 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_2817, 1), finch_size(_G_L_2817, 0), ))
                    ___G_L_2817_T_2882_staged_3699 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_G_L_2817, 1), finch_size(_G_L_2817, 0), ))
                    (__D_frontier_2809_prev_2845, __G_L_2817_T_2882, _D_reached_2810, _G_H_2820, _G_L_2817, _bucket_2831, _condition_2837, _delta_2807, _start_2808, D, ) = kernel_4dc5a789fc9d4985be27db1ff789a9ac(_G_L_2817, __D_frontier_2809_prev_2845, _D_reached_2810, _G_H_2820, _bucket_2831, _condition_2837, _delta_2807, _start_2808, D, __G_L_2817_T_2882, ___G_L_2817_T_2882_staged_3699, finch_size(_G_L_2817, 0), finch_size(_G_L_2817, 1), finch_size(___G_L_2817_T_2882_staged_3699, 0), finch_size(___G_L_2817_T_2882_staged_3699, 1))
                    ___G_L_2817_T_2882_staged_3699 = glam_release!(___G_L_2817_T_2882_staged_3699, glam_args)
                end
                __G_L_2817_stored_2885 = glam_dimension_size(_G_L_2817, 1)
                ___G_L_2817_T_2882_stored_2884 = glam_dimension_size(__G_L_2817_T_2882, 1)
                __G_H_2820_nonfill_2863 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_H_2820, 0), finch_size(_G_H_2820, 1), ))
                __G_L_2817_nonfill_2857 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_2817, 0), finch_size(_G_L_2817, 1), ))
                (___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_T_2882, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _D_reached_2810, _G_H_2820, _G_L_2817, _bucket_2831, _condition_2837, _delta_2807, _start_2808, D, ) = kernel_3d60eb6f3c6049fe816f2a8ec20a11b3(_G_H_2820, _G_L_2817, ___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2845, __G_L_2817_T_2882, __G_L_2817_stored_2885, _D_reached_2810, _bucket_2831, _condition_2837, _delta_2807, _start_2808, D, __G_H_2820_nonfill_2863, __G_L_2817_nonfill_2857, finch_size(_G_H_2820, 0), finch_size(_G_H_2820, 1), finch_size(_G_L_2817, 0), finch_size(_G_L_2817, 1))
                while _condition_2837[]
                    _condition_2837 = glam_release!(_condition_2837, glam_args)
                    _lo_2834 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_2835 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _D_frontier_2809 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _count_2833 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_2836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_T_2882, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _D_frontier_2809, _D_reached_2810, _G_H_2820, _G_L_2817, _bucket_2831, _condition_2836, _delta_2807, _hi_2835, _lo_2834, _start_2808, D, ) = kernel_17a58d385cf24d56b3af9b734cbf5162(_start_2808, _bucket_2831, _delta_2807, D, ___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_T_2882, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _D_reached_2810, _G_H_2820, _G_L_2817, _lo_2834, _hi_2835, _D_frontier_2809, _count_2833, _condition_2836, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1))
                    _count_2833 = glam_release!(_count_2833, glam_args)
                    while _condition_2836[]
                        _condition_2836 = glam_release!(_condition_2836, glam_args)
                        __D_frontier_2809_prev_2843 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1), ))
                        (___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2843, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_T_2882, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _D_frontier_2809, _G_H_2820, _G_L_2817, _bucket_2831, _delta_2807, _hi_2835, _lo_2834, _start_2808, D, ) = kernel_41a4865062e1456dbb6b6097a7280727(_D_frontier_2809, ___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_T_2882, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _G_H_2820, _G_L_2817, _bucket_2831, _delta_2807, _hi_2835, _lo_2834, _start_2808, D, __D_frontier_2809_prev_2843, finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1))
                        _D_reached_2810 = glam_release!(_D_reached_2810, glam_args)
                        __D_frontier_2809_stored_2883 = glam_dimension_size(_D_frontier_2809, 1)
                        _push_pull_cost_2886 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_cost_2887 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _push_pull_condition_2888 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2843, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_T_2882, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _D_frontier_2809, _G_H_2820, _G_L_2817, _bucket_2831, _delta_2807, _hi_2835, _lo_2834, _push_pull_condition_2888, _start_2808, D, ) = kernel_5970cc03c1da4739a65cd53cfa5b0c3b(_D_frontier_2809, __G_L_2817_T_2882, __D_frontier_2809_stored_2883, ___G_L_2817_T_2882_stored_2884, _G_L_2817, __G_L_2817_stored_2885, __D_frontier_2809_prev_2843, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_nonfill_2857, _G_H_2820, _bucket_2831, _delta_2807, _hi_2835, _lo_2834, _start_2808, D, _push_pull_cost_2886, _push_pull_cost_2887, _push_pull_condition_2888)
                        __D_frontier_2809_stored_2883 = glam_release!(__D_frontier_2809_stored_2883, glam_args)
                        _push_pull_cost_2886 = glam_release!(_push_pull_cost_2886, glam_args)
                        _push_pull_cost_2887 = glam_release!(_push_pull_cost_2887, glam_args)
                        if _push_pull_condition_2888[]
                            _push_pull_condition_2888 = glam_release!(_push_pull_condition_2888, glam_args)
                            _D_reached_2810 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_2809, 0), finch_size(__G_L_2817_T_2882, 0), ))
                            _short_circuit_4044 = Finch.ShortCircuitScalar{Inf, Float64}()
                            (___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2843, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_T_2882, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _D_reached_2810, _G_H_2820, _G_L_2817, _bucket_2831, _delta_2807, _hi_2835, _lo_2834, _start_2808, D, ) = kernel_5c8cdb883e1047169b01b6c188672755(_D_frontier_2809, __G_L_2817_T_2882, ___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2843, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _G_H_2820, _G_L_2817, _bucket_2831, _delta_2807, _hi_2835, _lo_2834, _start_2808, D, _D_reached_2810, _short_circuit_4044, finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1), finch_size(__G_L_2817_T_2882, 0))
                            _D_frontier_2809 = glam_release!(_D_frontier_2809, glam_args)
                            _short_circuit_4044 = glam_release!(_short_circuit_4044, glam_args)
                        else
                            _push_pull_condition_2888 = glam_release!(_push_pull_condition_2888, glam_args)
                            _D_reached_2810 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_frontier_2809, 0), finch_size(_G_L_2817, 1), ))
                            (___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2843, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_T_2882, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _D_reached_2810, _G_H_2820, _G_L_2817, _bucket_2831, _delta_2807, _hi_2835, _lo_2834, _start_2808, D, ) = kernel_f4cd78b2f8ea444791bce6c8a4f44384(_D_frontier_2809, _G_L_2817, ___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2843, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_T_2882, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _G_H_2820, _bucket_2831, _delta_2807, _hi_2835, _lo_2834, _start_2808, D, _D_reached_2810, finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1), finch_size(_G_L_2817, 1))
                            _D_frontier_2809 = glam_release!(_D_frontier_2809, glam_args)
                        end
                        _D_frontier_2809 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_reached_2810, 0), finch_size(_D_reached_2810, 1), ))
                        _count_2833 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        _condition_2836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2843, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_T_2882, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _D_frontier_2809, _D_reached_2810, _G_H_2820, _G_L_2817, _bucket_2831, _condition_2836, _delta_2807, _hi_2835, _lo_2834, _start_2808, D, ) = kernel_4b388e62031d447b9f34404d81f481c5(_D_reached_2810, _lo_2834, _hi_2835, D, ___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2843, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_T_2882, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _G_H_2820, _G_L_2817, _bucket_2831, _delta_2807, _start_2808, _D_frontier_2809, _count_2833, _condition_2836, finch_size(_D_reached_2810, 0), finch_size(_D_reached_2810, 1), finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1))
                        _count_2833 = glam_release!(_count_2833, glam_args)
                        while _condition_2836[]
                            _condition_2836 = glam_release!(_condition_2836, glam_args)
                            _active_2844 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_2809_prev_2843, 0), finch_size(__D_frontier_2809_prev_2843, 1), ))
                            _active_result_2858 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(__D_frontier_2809_prev_2843, 0), finch_size(__D_frontier_2809_prev_2843, 1), ))
                            __D_reached_2810_new_2855 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_2809_prev_2843, 0), finch_size(__D_frontier_2809_prev_2843, 1), ))
                            __D_reached_2810_merged_2856 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_frontier_2809_prev_2843, 0), finch_size(__D_frontier_2809_prev_2843, 1), ))
                            _count_2833 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            _condition_2836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            glam_release!(_D_reached_2810, glam_args)
                            (___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2843, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_T_2882, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _D_frontier_2809, _D_reached_2810, _G_H_2820, _G_L_2817, _bucket_2831, _condition_2836, _delta_2807, _hi_2835, _lo_2834, _start_2808, D, ) = kernel_2a0dd8c33df142d2b69f1c72a6af8457(__D_frontier_2809_prev_2843, _D_frontier_2809, __G_L_2817_nonfill_2857, _G_L_2817, _D_reached_2810, _lo_2834, _hi_2835, D, ___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_T_2882, __G_L_2817_stored_2885, _G_H_2820, _bucket_2831, _delta_2807, _start_2808, _active_2844, _active_result_2858, __D_reached_2810_new_2855, __D_reached_2810_merged_2856, _count_2833, _condition_2836, finch_size(__D_frontier_2809_prev_2843, 0), finch_size(__D_frontier_2809_prev_2843, 1), finch_size(_D_frontier_2809, 0), finch_size(_D_frontier_2809, 1), finch_size(__G_L_2817_nonfill_2857, 1), finch_size(_active_2844, 0), finch_size(_active_2844, 1), finch_size(_active_result_2858, 0), finch_size(_active_result_2858, 1), finch_size(__D_reached_2810_merged_2856, 0), finch_size(__D_reached_2810_merged_2856, 1))
                            __D_reached_2810_new_2855 = glam_release!(__D_reached_2810_new_2855, glam_args)
                            _active_2844 = glam_release!(_active_2844, glam_args)
                            _active_result_2858 = glam_release!(_active_result_2858, glam_args)
                            _count_2833 = glam_release!(_count_2833, glam_args)
                        end
                        _condition_2836 = glam_release!(_condition_2836, glam_args)
                        break
                    end
                    _condition_2836 = glam_release!(_condition_2836, glam_args)
                    _D_frontier_2809 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_2846 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), finch_size(D, 1), ))
                    _active_result_2864 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_reached_2810_new_2861 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    __D_reached_2810_merged_2862 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(D, 0), finch_size(D, 1), ))
                    _remaining_2832 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_2837 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    glam_release!(_D_reached_2810, glam_args)
                    (___G_L_2817_T_2882_stored_2884, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, __G_L_2817_T_2882, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _D_reached_2810, _G_H_2820, _G_L_2817, _bucket_2831, _condition_2837, _delta_2807, _start_2808, D, ) = kernel_9daa846e1c644a42a12c4396bf52df7c(D, _lo_2834, _hi_2835, __D_frontier_2809_prev_2845, __G_H_2820_nonfill_2863, _G_H_2820, _D_reached_2810, _bucket_2831, _start_2808, _delta_2807, ___G_L_2817_T_2882_stored_2884, __G_L_2817_T_2882, __G_L_2817_nonfill_2857, __G_L_2817_stored_2885, _G_L_2817, _D_frontier_2809, _active_2846, _active_result_2864, __D_reached_2810_new_2861, __D_reached_2810_merged_2862, _remaining_2832, _condition_2837, finch_size(D, 0), finch_size(D, 1), finch_size(__D_frontier_2809_prev_2845, 0), finch_size(__D_frontier_2809_prev_2845, 1), finch_size(__G_H_2820_nonfill_2863, 1), finch_size(_D_frontier_2809, 1), finch_size(_active_2846, 0), finch_size(_active_2846, 1), finch_size(_active_result_2864, 0), finch_size(_active_result_2864, 1), finch_size(__D_reached_2810_merged_2862, 0), finch_size(__D_reached_2810_merged_2862, 1))
                    __D_reached_2810_new_2861 = glam_release!(__D_reached_2810_new_2861, glam_args)
                    _D_frontier_2809 = glam_release!(_D_frontier_2809, glam_args)
                    _active_2846 = glam_release!(_active_2846, glam_args)
                    _active_result_2864 = glam_release!(_active_result_2864, glam_args)
                    _hi_2835 = glam_release!(_hi_2835, glam_args)
                    _lo_2834 = glam_release!(_lo_2834, glam_args)
                    _remaining_2832 = glam_release!(_remaining_2832, glam_args)
                end
                _condition_2837 = glam_release!(_condition_2837, glam_args)
                break
            end
            _condition_2837 = glam_release!(_condition_2837, glam_args)
            _G_H_2820 = glam_release!(_G_H_2820, glam_args)
            _G_L_2817 = glam_release!(_G_L_2817, glam_args)
            _bucket_2831 = glam_release!(_bucket_2831, glam_args)
            _delta_2807 = glam_release!(_delta_2807, glam_args)
            _start_2808 = glam_release!(_start_2808, glam_args)
        end
    else
        _condition_2840 = glam_release!(_condition_2840, glam_args)
        _changed_2918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_2918, D, G, ) = kernel_811afbb4d7a947cfaea8ab7fe69ef7fd(D, G, _changed_2918)
        while _changed_2918[]
            _changed_2918 = glam_release!(_changed_2918, glam_args)
            _D_prev_2847 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            (_D_prev_2847, D, D_new, G, ) = kernel_3ccee0ff4b184074a63ccac849f05f70(D, G, _D_prev_2847, D_new, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            __G_T_2889_found_2902 = glam_has_transpose(G, (1, 0,))
            if __G_T_2889_found_2902[]
                __G_T_2889_found_2902 = glam_release!(__G_T_2889_found_2902, glam_args)
                _G_T_2889 = glam_transpose(G, (1, 0,))
            else
                __G_T_2889_found_2902 = glam_release!(__G_T_2889_found_2902, glam_args)
                _G_T_2889 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), finch_size(G, 0), ))
                __G_T_2889_staged_4340 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 1), finch_size(G, 0), ))
                (_D_prev_2847, _G_T_2889, D, D_new, G, ) = kernel_8125e653798f41c8b93159416386d7c3(G, _D_prev_2847, D, D_new, _G_T_2889, __G_T_2889_staged_4340, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_2889_staged_4340, 0), finch_size(__G_T_2889_staged_4340, 1))
                __G_T_2889_staged_4340 = glam_release!(__G_T_2889_staged_4340, glam_args)
            end
            _G_stored_2892 = glam_dimension_size(G, 1)
            __G_T_2889_stored_2891 = glam_dimension_size(_G_T_2889, 1)
            _changed_2905 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_2889_stored_2891, _D_prev_2847, _G_T_2889, _G_stored_2892, _changed_2905, D, D_new, G, ) = kernel_8815b5adb2574f10bcf98e93d8e14e5e(__G_T_2889_stored_2891, _D_prev_2847, _G_T_2889, _G_stored_2892, D, D_new, G, _changed_2905)
            while _changed_2905[]
                _changed_2905 = glam_release!(_changed_2905, glam_args)
                __D_prev_2847_prev_2906 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_2847, 0), finch_size(_D_prev_2847, 1), ))
                _D_new_prev_2914 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D_new, 0), finch_size(D_new, 1), ))
                _active_2848 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_prev_2847, 0), finch_size(_D_prev_2847, 1), ))
                (__D_prev_2847_prev_2906, __G_T_2889_stored_2891, _D_new_prev_2914, _D_prev_2847, _G_T_2889, _G_stored_2892, _active_2848, D, G, ) = kernel_593b32bce78341188495fe7d3fccaaad(_D_prev_2847, D_new, D, __G_T_2889_stored_2891, _G_T_2889, _G_stored_2892, G, __D_prev_2847_prev_2906, _D_new_prev_2914, _active_2848, finch_size(_D_prev_2847, 0), finch_size(_D_prev_2847, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_active_2848, 0), finch_size(_active_2848, 1))
                D_new = glam_release!(D_new, glam_args)
                __active_2848_stored_2890 = glam_dimension_size(_active_2848, 1)
                _push_pull_cost_2893 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_2894 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_2895 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_prev_2847_prev_2906, __G_T_2889_stored_2891, _D_new_prev_2914, _D_prev_2847, _G_T_2889, _G_stored_2892, _active_2848, _push_pull_condition_2895, D, G, ) = kernel_ecf94fd6cc184c52a9fb5d5b76309174(_active_2848, _G_T_2889, __active_2848_stored_2890, __G_T_2889_stored_2891, G, _G_stored_2892, __D_prev_2847_prev_2906, _D_new_prev_2914, _D_prev_2847, D, _push_pull_cost_2893, _push_pull_cost_2894, _push_pull_condition_2895)
                __active_2848_stored_2890 = glam_release!(__active_2848_stored_2890, glam_args)
                _push_pull_cost_2893 = glam_release!(_push_pull_cost_2893, glam_args)
                _push_pull_cost_2894 = glam_release!(_push_pull_cost_2894, glam_args)
                if _push_pull_condition_2895[]
                    _push_pull_condition_2895 = glam_release!(_push_pull_condition_2895, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_2848, 0), finch_size(_G_T_2889, 0), ))
                    _short_circuit_4479 = Finch.ShortCircuitScalar{Inf, Float64}()
                    (__D_prev_2847_prev_2906, __G_T_2889_stored_2891, _D_new_prev_2914, _D_prev_2847, _G_T_2889, _G_stored_2892, D, D_new, G, ) = kernel_93e50e9caa154cfa987602ccbd69fccb(_active_2848, _G_T_2889, __D_prev_2847_prev_2906, __G_T_2889_stored_2891, _D_new_prev_2914, _D_prev_2847, _G_stored_2892, D, G, D_new, _short_circuit_4479, finch_size(_active_2848, 0), finch_size(_active_2848, 1), finch_size(_G_T_2889, 0))
                    _active_2848 = glam_release!(_active_2848, glam_args)
                    _short_circuit_4479 = glam_release!(_short_circuit_4479, glam_args)
                else
                    _push_pull_condition_2895 = glam_release!(_push_pull_condition_2895, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_2848, 0), finch_size(G, 1), ))
                    (__D_prev_2847_prev_2906, __G_T_2889_stored_2891, _D_new_prev_2914, _D_prev_2847, _G_T_2889, _G_stored_2892, D, D_new, G, ) = kernel_9d2c431c8358402da66f8418a62e9866(_active_2848, G, __D_prev_2847_prev_2906, __G_T_2889_stored_2891, _D_new_prev_2914, _D_prev_2847, _G_T_2889, _G_stored_2892, D, D_new, finch_size(_active_2848, 0), finch_size(_active_2848, 1), finch_size(G, 1))
                    _active_2848 = glam_release!(_active_2848, glam_args)
                end
                __D_prev_2847_changed_2909 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_changed_2913 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_new_changed_2917 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_2905 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_2889_stored_2891, _D_prev_2847, _G_T_2889, _G_stored_2892, _changed_2905, D, D_new, G, ) = kernel_ac9e8cd032ce41dbbee2fc5f81dbe13b(D, D_new, _D_prev_2847, __D_prev_2847_prev_2906, _D_new_prev_2914, __G_T_2889_stored_2891, _G_T_2889, _G_stored_2892, G, __D_prev_2847_changed_2909, _D_changed_2913, _D_new_changed_2917, _changed_2905, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_2847, 0), finch_size(_D_prev_2847, 1))
                __D_prev_2847_changed_2909 = glam_release!(__D_prev_2847_changed_2909, glam_args)
                __D_prev_2847_prev_2906 = glam_release!(__D_prev_2847_prev_2906, glam_args)
                _D_changed_2913 = glam_release!(_D_changed_2913, glam_args)
                _D_new_changed_2917 = glam_release!(_D_new_changed_2917, glam_args)
                _D_new_prev_2914 = glam_release!(_D_new_prev_2914, glam_args)
            end
            _changed_2905 = glam_release!(_changed_2905, glam_args)
            break
        end
        _changed_2918 = glam_release!(_changed_2918, glam_args)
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
