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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#21926 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#21927 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#21927, D, G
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
    Finch.@finch_kernel function kernel_84508801a38f42db80187edd7ee7d689(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#21887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#21888 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#21901 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#21925 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#21925, #delta#21887, #start#21888, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = 1
        v7 = 1
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_3e5433d9580646c4a72e01e81c2e51a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v2[] <<Finch.initwrite(0.0)>>= 2.0
        v3 .= Inf
        for v10 = 1:v6
            for v11 = 1:v7
                v3[] <<min>>= v0[v11,v10]
            end
        end
        v4 .= true
        for v12 = 1:v8
            for v13 = 1:v9
                v4[] &= Finch.or(isequal(v1[v13,v12],Inf),!((v2[] <= v1[v13,v12])))
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v2,v3,v0,v1
    end
end)

# block kernel 2
# arguments: #delta#21887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#21888 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#21902 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#21903 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21911 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#21902, #condition#21911, #delta#21887, #start#21888, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7c4fd9b5a0ae42dfb9b3270f51eb6a30(v0,v1,v2,v3,v4,v5,v6)
        v4[] <<Finch.initwrite(0)>>= 0
        v5[] <<Finch.initwrite(0)>>= 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

# block kernel 3
# arguments: #start#21888 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#21902 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#21887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#21905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#21889 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#21904 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21910 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#21889, #bucket#21902, #condition#21910, #delta#21887, #hi#21906, #lo#21905, #start#21888, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v11 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_946ad778b68d4602ab698433cbe5eb1f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        v5[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v7 .= Inf
        for v16 = 1:v10
            for v17 = 1:v11
                v7[v17,v16] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v17,v16] >= v5[]),(v3[v17,v16] < v6[])),v3[v17,v16],Inf)
            end
        end
        v8 .= 0
        for v18 = 1:v14
            for v19 = 1:v15
                v8[] += !isequal(v7[v19,v18],Inf)
            end
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v7,v1,v9,v2,v6,v5,v0,v3,v4
    end
end)

# block kernel 4
# arguments: #D_bucket#21889 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#21905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#21902 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#21887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#21888 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#21890 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#21907 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#21904 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21910 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#21889, #bucket#21902, #condition#21910, #delta#21887, #hi#21906, #lo#21905, #start#21888, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_9cfb60f84571419588f1d19e98c7a6aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v16,v17,v18,v19,v20,v21)
        v9 .= Inf
        for v22 = 1:v18
            for v23 = 1:v19
                if !isequal(v8[v23,v22],Inf)
                    for v24 = 1:v15
                        if !isequal((v8[v23,v22] + v1[v24,v23]),Inf)
                            v9[v24,v22] <<min>>= (v8[v23,v22] + v1[v24,v23])
                        end
                    end
                end
            end
        end
        for v25 = 1:v20
            for v26 = 1:v21
                v2[v26,v25] <<min>>= v9[v26,v25]
            end
        end
        v0 .= Inf
        for v27 = 1:v16
            for v28 = 1:v17
                v0[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v28,v27] >= v3[]),(v2[v28,v27] < v4[])),v2[v28,v27],Inf)
            end
        end
        v10 .= 0
        for v29 = 1:v12
            for v30 = 1:v13
                v10[] += !isequal(v0[v30,v29],v8[v30,v29])
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v0,v5,v11,v6,v4,v3,v7,v2,v1
    end
end)

# block kernel 5
# arguments: #bucket#21902 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#21888 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#21887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#21903 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21911 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#21902, #condition#21911, #delta#21887, #start#21888, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_7c60dddf93824bd8a2b077d3a55f97a4(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v0[] += 1
        v5 .= 0
        for v11 = 1:v7
            for v12 = 1:v8
                v5[] += Finch.and((v1[v12,v11] >= (v2[] + (v0[] * v3[]))),!isequal(v1[v12,v11],Inf))
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v0,v6,v3,v2,v1,v4
    end
end)

# block kernel 6
# arguments: #delta#21887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#21888 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#21895 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#21898 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#21912 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#21913 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21924 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#21898, #G_L#21895, #bucket#21912, #condition#21924, #delta#21887, #start#21888, D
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
    Finch.@finch_kernel function kernel_da91f6f34b07481c847ff9a254949216(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
        v6[] <<Finch.initwrite(0)>>= 0
        v7[] <<Finch.initwrite(0)>>= 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v5,v4,v6,v8,v0,v2,v3
    end
end)

# block kernel 7
# arguments: #start#21888 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#21912 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#21887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#21898 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#21895 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#21915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21916 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#21889 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #count#21914 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21923 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#21889, #G_H#21898, #G_L#21895, #bucket#21912, #condition#21923, #delta#21887, #hi#21916, #lo#21915, #start#21888, D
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
    Finch.@finch_kernel function kernel_5ac4b069b2e04b6f81dcf9c2fe7438d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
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

# block kernel 8
# arguments: #D_bucket#21889 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#21895 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#21915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21916 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#21898 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#21912 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#21887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#21888 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket_prev#21890 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#21917 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#21914 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21923 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#21889, #G_H#21898, #G_L#21895, #bucket#21912, #condition#21923, #delta#21887, #hi#21916, #lo#21915, #start#21888, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_4066a9cc7cf64dd69505d0c50ff2c8e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v17,v18,v21,v22,v23,v24)
        v10 .= Inf
        for v25 = 1:v21
            for v26 = 1:v22
                if !isequal(v9[v26,v25],Inf)
                    for v27 = 1:v16
                        if !isequal((v9[v26,v25] + v1[v27,v26]),Inf)
                            v10[v27,v25] <<min>>= (v9[v26,v25] + v1[v27,v26])
                        end
                    end
                end
            end
        end
        for v28 = 1:v23
            for v29 = 1:v24
                v2[v29,v28] <<min>>= v10[v29,v28]
            end
        end
        v0 .= Inf
        for v30 = 1:v17
            for v31 = 1:v18
                v0[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v2[v31,v30] >= v3[]),(v2[v31,v30] < v4[])),v2[v31,v30],Inf)
            end
        end
        v11 .= 0
        for v32 = 1:v13
            for v33 = 1:v14
                v11[] += !isequal(v0[v33,v32],v9[v33,v32])
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v11[] > 0)
        return v0,v5,v1,v6,v12,v7,v4,v3,v8,v2
    end
end)

# block kernel 9
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#21915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#21916 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#21898 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#21912 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#21888 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#21887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#21895 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#21889 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#21920 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#21913 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21924 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#21898, #G_L#21895, #bucket#21912, #condition#21924, #delta#21887, #start#21888, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_361e3978063c4806b9314d85d6687fe2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19,v20,v21)
        v8 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                v8[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v0[v23,v22] >= v1[]),(v0[v23,v22] < v2[])),v0[v23,v22],Inf)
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
        return v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 10
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#21928 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#21928, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e80a7fbeb5144983a6130edda390cf73(v0,v1,v2)
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#21929 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#21928 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#21928, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = 1
        v6 = 1
        v8 = 1
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_bd926afb38a4473a8bad49b16cf16607(v0,v1,v2,v3,v4,v5,v6,v8,v11,v12)
        v2 .= Inf
        for v13 = 1:v5
            for v14 = 1:v6
                v2[v14,v13] <<Finch.initwrite(Inf)>>= v0[v14,v13]
            end
        end
        v3 .= Inf
        for v15 = 1:v5
            for v16 = 1:v6
                if !isequal(v0[v16,v15],Inf)
                    for v17 = 1:v8
                        v3[v17,v15] <<min>>= (v0[v16,v15] + v1[v17,v16])
                    end
                end
            end
        end
        for v18 = 1:v11
            for v19 = 1:v12
                v0[v19,v18] <<min>>= v3[v19,v18]
            end
        end
        v4 .= false
        for v20 = 1:v5
            for v21 = 1:v6
                v4[] |= !isequal(v0[v21,v20],v2[v21,v20])
            end
        end
        return v4,v0,v1
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_21926, _condition_21927, _delta_21887, _start_21888, _ok_21901, _condition_21925, _bucket_21902, _remaining_21903, _condition_21911, _lo_21905, _hi_21906, _D_bucket_21889, _count_21904, _condition_21910, _D_bucket_prev_21890, _D_reached_21907, _G_L_21895, _G_H_21898, _bucket_21912, _remaining_21913, _condition_21924, _lo_21915, _hi_21916, _count_21914, _condition_21923, _D_reached_21917, _D_reached_heavy_21920, _changed_21928, _D_prev_21929, D_new
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_21926 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_21927 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_21927, D, G, ) = kernel_84508801a38f42db80187edd7ee7d689(S, G, D, _ok_21926, _condition_21927, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_21926 = glam_release!(_ok_21926, glam_args)
    if _condition_21927[]
        _condition_21927 = glam_release!(_condition_21927, glam_args)
        _delta_21887 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_21888 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_21901 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_21925 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_21925, _delta_21887, _start_21888, D, G, ) = kernel_3e5433d9580646c4a72e01e81c2e51a3(D, G, _delta_21887, _start_21888, _ok_21901, _condition_21925, finch_size(D, 0), finch_size(D, 1), finch_size(G, 0), finch_size(G, 1))
        _ok_21901 = glam_release!(_ok_21901, glam_args)
        if _condition_21925[]
            _condition_21925 = glam_release!(_condition_21925, glam_args)
            _bucket_21902 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_21903 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_21911 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_21902, _condition_21911, _delta_21887, _start_21888, D, G, ) = kernel_7c4fd9b5a0ae42dfb9b3270f51eb6a30(_delta_21887, _start_21888, D, G, _bucket_21902, _remaining_21903, _condition_21911)
            _remaining_21903 = glam_release!(_remaining_21903, glam_args)
            while _condition_21911[]
                _condition_21911 = glam_release!(_condition_21911, glam_args)
                _lo_21905 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_21906 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_21889 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_21904 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_21910 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_21889, _bucket_21902, _condition_21910, _delta_21887, _hi_21906, _lo_21905, _start_21888, D, G, ) = kernel_946ad778b68d4602ab698433cbe5eb1f(_start_21888, _bucket_21902, _delta_21887, D, G, _lo_21905, _hi_21906, _D_bucket_21889, _count_21904, _condition_21910, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_21889, 0), finch_size(_D_bucket_21889, 1))
                _count_21904 = glam_release!(_count_21904, glam_args)
                while _condition_21910[]
                    _condition_21910 = glam_release!(_condition_21910, glam_args)
                    _D_bucket_prev_21890 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_21889, 0), finch_size(_D_bucket_21889, 1), ))
                    _D_reached_21907 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_21889, 0), finch_size(_D_bucket_21889, 1), ))
                    _count_21904 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_21910 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_bucket_prev_21890, _D_bucket_21889 = _D_bucket_21889, _D_bucket_prev_21890
                    (_D_bucket_21889, _bucket_21902, _condition_21910, _delta_21887, _hi_21906, _lo_21905, _start_21888, D, G, ) = kernel_9cfb60f84571419588f1d19e98c7a6aa(_D_bucket_21889, G, D, _lo_21905, _hi_21906, _bucket_21902, _delta_21887, _start_21888, _D_bucket_prev_21890, _D_reached_21907, _count_21904, _condition_21910, finch_size(_D_bucket_21889, 0), finch_size(_D_bucket_21889, 1), finch_size(G, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_21890, 0), finch_size(_D_bucket_prev_21890, 1), finch_size(_D_reached_21907, 0), finch_size(_D_reached_21907, 1))
                    _D_bucket_prev_21890 = glam_release!(_D_bucket_prev_21890, glam_args)
                    _D_reached_21907 = glam_release!(_D_reached_21907, glam_args)
                    _count_21904 = glam_release!(_count_21904, glam_args)
                end
                _condition_21910 = glam_release!(_condition_21910, glam_args)
                _remaining_21903 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_21911 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_21902, _condition_21911, _delta_21887, _start_21888, D, G, ) = kernel_7c60dddf93824bd8a2b077d3a55f97a4(_bucket_21902, D, _start_21888, _delta_21887, G, _remaining_21903, _condition_21911, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_21889 = glam_release!(_D_bucket_21889, glam_args)
                _hi_21906 = glam_release!(_hi_21906, glam_args)
                _lo_21905 = glam_release!(_lo_21905, glam_args)
                _remaining_21903 = glam_release!(_remaining_21903, glam_args)
            end
            _condition_21911 = glam_release!(_condition_21911, glam_args)
            _bucket_21902 = glam_release!(_bucket_21902, glam_args)
            _delta_21887 = glam_release!(_delta_21887, glam_args)
            _start_21888 = glam_release!(_start_21888, glam_args)
        else
            _condition_21925 = glam_release!(_condition_21925, glam_args)
            _G_L_21895 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_21898 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_21912 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_21913 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_21924 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_21898, _G_L_21895, _bucket_21912, _condition_21924, _delta_21887, _start_21888, D, ) = kernel_da91f6f34b07481c847ff9a254949216(_delta_21887, G, _start_21888, D, _G_L_21895, _G_H_21898, _bucket_21912, _remaining_21913, _condition_21924, finch_size(G, 0), finch_size(G, 1))
            _remaining_21913 = glam_release!(_remaining_21913, glam_args)
            while _condition_21924[]
                _condition_21924 = glam_release!(_condition_21924, glam_args)
                _lo_21915 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_21916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_bucket_21889 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _count_21914 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_21923 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_21889, _G_H_21898, _G_L_21895, _bucket_21912, _condition_21923, _delta_21887, _hi_21916, _lo_21915, _start_21888, D, ) = kernel_5ac4b069b2e04b6f81dcf9c2fe7438d9(_start_21888, _bucket_21912, _delta_21887, D, _G_H_21898, _G_L_21895, _lo_21915, _hi_21916, _D_bucket_21889, _count_21914, _condition_21923, finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_21889, 0), finch_size(_D_bucket_21889, 1))
                _count_21914 = glam_release!(_count_21914, glam_args)
                while _condition_21923[]
                    _condition_21923 = glam_release!(_condition_21923, glam_args)
                    _D_bucket_prev_21890 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_21889, 0), finch_size(_D_bucket_21889, 1), ))
                    _D_reached_21917 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_21889, 0), finch_size(_D_bucket_21889, 1), ))
                    _count_21914 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_21923 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _D_bucket_prev_21890, _D_bucket_21889 = _D_bucket_21889, _D_bucket_prev_21890
                    (_D_bucket_21889, _G_H_21898, _G_L_21895, _bucket_21912, _condition_21923, _delta_21887, _hi_21916, _lo_21915, _start_21888, D, ) = kernel_4066a9cc7cf64dd69505d0c50ff2c8e9(_D_bucket_21889, _G_L_21895, D, _lo_21915, _hi_21916, _G_H_21898, _bucket_21912, _delta_21887, _start_21888, _D_bucket_prev_21890, _D_reached_21917, _count_21914, _condition_21923, finch_size(_D_bucket_21889, 0), finch_size(_D_bucket_21889, 1), finch_size(_G_L_21895, 1), finch_size(D, 0), finch_size(D, 1), finch_size(_D_bucket_prev_21890, 0), finch_size(_D_bucket_prev_21890, 1), finch_size(_D_reached_21917, 0), finch_size(_D_reached_21917, 1))
                    _D_bucket_prev_21890 = glam_release!(_D_bucket_prev_21890, glam_args)
                    _D_reached_21917 = glam_release!(_D_reached_21917, glam_args)
                    _count_21914 = glam_release!(_count_21914, glam_args)
                end
                _condition_21923 = glam_release!(_condition_21923, glam_args)
                _D_bucket_21889 = glam_release!(_D_bucket_21889, glam_args)
                _D_bucket_21889 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_heavy_21920 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_21913 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_21924 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_21898, _G_L_21895, _bucket_21912, _condition_21924, _delta_21887, _start_21888, D, ) = kernel_361e3978063c4806b9314d85d6687fe2(D, _lo_21915, _hi_21916, _G_H_21898, _bucket_21912, _start_21888, _delta_21887, _G_L_21895, _D_bucket_21889, _D_reached_heavy_21920, _remaining_21913, _condition_21924, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_21898, 1), finch_size(_D_bucket_21889, 0), finch_size(_D_bucket_21889, 1), finch_size(_D_reached_heavy_21920, 0), finch_size(_D_reached_heavy_21920, 1))
                _D_bucket_21889 = glam_release!(_D_bucket_21889, glam_args)
                _D_reached_heavy_21920 = glam_release!(_D_reached_heavy_21920, glam_args)
                _hi_21916 = glam_release!(_hi_21916, glam_args)
                _lo_21915 = glam_release!(_lo_21915, glam_args)
                _remaining_21913 = glam_release!(_remaining_21913, glam_args)
            end
            _condition_21924 = glam_release!(_condition_21924, glam_args)
            _G_H_21898 = glam_release!(_G_H_21898, glam_args)
            _G_L_21895 = glam_release!(_G_L_21895, glam_args)
            _bucket_21912 = glam_release!(_bucket_21912, glam_args)
            _delta_21887 = glam_release!(_delta_21887, glam_args)
            _start_21888 = glam_release!(_start_21888, glam_args)
        end
    else
        _condition_21927 = glam_release!(_condition_21927, glam_args)
        _changed_21928 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_21928, D, G, ) = kernel_e80a7fbeb5144983a6130edda390cf73(D, G, _changed_21928)
        while _changed_21928[]
            _changed_21928 = glam_release!(_changed_21928, glam_args)
            _D_prev_21929 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_21928 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_changed_21928, D, G, ) = kernel_bd926afb38a4473a8bad49b16cf16607(D, G, _D_prev_21929, D_new, _changed_21928, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _D_prev_21929 = glam_release!(_D_prev_21929, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_21928 = glam_release!(_changed_21928, glam_args)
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
