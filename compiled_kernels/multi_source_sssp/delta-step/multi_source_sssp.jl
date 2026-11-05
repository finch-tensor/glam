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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#18248 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#18249 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#18249, D, G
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
    Finch.@finch_kernel function kernel_56a21e0705c447bc95f6b8e9ebe77e7e(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#18218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18219 :: FiberTensorFType(ElementLevelFType(fv=inf)), #ok#18232 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#18247 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#18247, #delta#18218, #start#18219, D, G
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
    Finch.@finch_kernel function kernel_85b685dec94c4dfcbdda7c45411d4114(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v2 .= 0.0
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
# arguments: #delta#18218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18219 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18233 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#18234 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18239 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#18233, #condition#18239, #delta#18218, #start#18219, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ba62c10fc7744205b7a229bf565946fa(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: #start#18219 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#18233 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#18236 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#18220 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18235 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18238 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#18220, #bucket#18233, #condition#18238, #delta#18218, #hi#18237, #lo#18236, #start#18219, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = 1
        v11 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_07c18d2fb51a40e995123cc36b13af48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v15)
        v5 .= 0.0
        v5[] <<Finch.initwrite(0.0)>>= (v0[] + (v1[] * v2[]))
        v6 .= 0.0
        v6[] <<Finch.initwrite(0.0)>>= (v0[] + ((v1[] + 1) * v2[]))
        v7 .= Inf
        for v16 = 1:v10
            for v17 = 1:v11
                if !isequal(ifelse(Finch.and((v3[v17,v16] >= v5[]),(v3[v17,v16] < v6[])),v3[v17,v16],Inf),Inf)
                    v7[v17,v16] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v3[v17,v16] >= v5[]),(v3[v17,v16] < v6[])),v3[v17,v16],Inf)
                end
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
# arguments: #D_frontier#18220 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#18236 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#18233 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18219 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#18221 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18235 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18238 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#18220, #bucket#18233, #condition#18238, #delta#18218, #hi#18237, #lo#18236, #start#18219, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v12 = 1
        v14 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_77a18279a9d643d3868460d6335843ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v17,v18)
        v8 .= Inf
        for v19 = 1:v11
            for v20 = 1:v12
                if !isequal(v0[v20,v19],Inf)
                    for v21 = 1:v14
                        if !isequal((v0[v20,v19] + v1[v21,v20]),Inf)
                            v8[v21,v19] <<min>>= (v0[v20,v19] + v1[v21,v20])
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v22 = 1:v17
            for v23 = 1:v18
                if !isequal(ifelse(Finch.and(Finch.and((v8[v23,v22] >= v2[]),(v8[v23,v22] < v3[])),!isequal(min(v8[v23,v22],v4[v23,v22]),v4[v23,v22])),v8[v23,v22],Inf),Inf)
                    v0[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v8[v23,v22] >= v2[]),(v8[v23,v22] < v3[])),!isequal(min(v8[v23,v22],v4[v23,v22]),v4[v23,v22])),v8[v23,v22],Inf)
                end
            end
        end
        for v24 = 1:v17
            for v25 = 1:v18
                v4[v25,v24] <<min>>= v8[v25,v24]
            end
        end
        v9 .= 0
        for v26 = 1:v11
            for v27 = 1:v12
                v9[] += !isequal(v0[v27,v26],Inf)
            end
        end
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= (v9[] > 0)
        return v0,v5,v10,v6,v3,v2,v7,v4,v1
    end
end)

# block kernel 5
# arguments: #bucket#18233 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#18219 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#18218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#18234 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18239 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#18233, #condition#18239, #delta#18218, #start#18219, D, G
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
    Finch.@finch_kernel function kernel_e4d9cbc2997b4cb5813e5a115b1eaf94(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: #delta#18218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #start#18219 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#18226 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#18229 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18240 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#18241 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18246 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#18229, #G_L#18226, #bucket#18240, #condition#18246, #delta#18218, #start#18219, D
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
    Finch.@finch_kernel function kernel_b6e20bf338ff47909b649eff2c5574e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 7
# arguments: #start#18219 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#18240 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18229 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#18226 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#18243 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_frontier#18220 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18242 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18245 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#18220, #G_H#18229, #G_L#18226, #bucket#18240, #condition#18245, #delta#18218, #hi#18244, #lo#18243, #start#18219, D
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
    Finch.@finch_kernel function kernel_3fda83dbf7ae43809a0e986e8aba5d60(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v18)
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

# block kernel 8
# arguments: #D_frontier#18220 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#18226 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#18243 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#18229 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18240 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#18218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#18219 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#18221 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #count#18242 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18245 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_frontier#18220, #G_H#18229, #G_L#18226, #bucket#18240, #condition#18245, #delta#18218, #hi#18244, #lo#18243, #start#18219, D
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
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v15 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_be4128de33fa4aa8bc8561882c786257(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v20,v21)
        v9 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                if !isequal(v0[v23,v22],Inf)
                    for v24 = 1:v15
                        if !isequal((v0[v23,v22] + v1[v24,v23]),Inf)
                            v9[v24,v22] <<min>>= (v0[v23,v22] + v1[v24,v23])
                        end
                    end
                end
            end
        end
        v0 .= Inf
        for v25 = 1:v20
            for v26 = 1:v21
                if !isequal(ifelse(Finch.and(Finch.and((v9[v26,v25] >= v2[]),(v9[v26,v25] < v3[])),!isequal(min(v9[v26,v25],v4[v26,v25]),v4[v26,v25])),v9[v26,v25],Inf),Inf)
                    v0[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(Finch.and((v9[v26,v25] >= v2[]),(v9[v26,v25] < v3[])),!isequal(min(v9[v26,v25],v4[v26,v25]),v4[v26,v25])),v9[v26,v25],Inf)
                end
            end
        end
        for v27 = 1:v20
            for v28 = 1:v21
                v4[v28,v27] <<min>>= v9[v28,v27]
            end
        end
        v10 .= 0
        for v29 = 1:v12
            for v30 = 1:v13
                v10[] += !isequal(v0[v30,v29],Inf)
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v0,v5,v1,v6,v11,v7,v3,v2,v8,v4
    end
end)

# block kernel 9
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#18243 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#18244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#18229 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#18240 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#18219 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#18218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#18226 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_frontier#18220 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_reached#18221 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#18241 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#18246 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_H#18229, #G_L#18226, #bucket#18240, #condition#18246, #delta#18218, #start#18219, D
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
    Finch.@finch_kernel function kernel_311117e4b6fe4d9baeb4159ba7c6b138(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19,v20,v21)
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
        return v3,v7,v4,v11,v6,v5,v0
    end
end)

# block kernel 10
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#18250 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#18250, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a70b151a48f94f9eb0bb99db9e7a3bd5(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= true
        return v2,v0,v1
    end
end)

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18251 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#18250 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#18250, D, G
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
    Finch.@finch_kernel function kernel_f97ec0ff87734bc99220afcee98d2bb1(v0,v1,v2,v3,v4,v5,v6,v8,v11,v12)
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
    local D, _ok_18248, _condition_18249, _delta_18218, _start_18219, _ok_18232, _condition_18247, _bucket_18233, _remaining_18234, _condition_18239, _lo_18236, _hi_18237, _D_frontier_18220, _count_18235, _condition_18238, _D_reached_18221, _G_L_18226, _G_H_18229, _bucket_18240, _remaining_18241, _condition_18246, _lo_18243, _hi_18244, _count_18242, _condition_18245, _changed_18250, _D_prev_18251, D_new
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_18248 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_18249 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_18249, D, G, ) = kernel_56a21e0705c447bc95f6b8e9ebe77e7e(S, G, D, _ok_18248, _condition_18249, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_18248 = glam_release!(_ok_18248, glam_args)
    if _condition_18249[]
        _condition_18249 = glam_release!(_condition_18249, glam_args)
        _delta_18218 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_18219 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _ok_18232 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_18247 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_condition_18247, _delta_18218, _start_18219, D, G, ) = kernel_85b685dec94c4dfcbdda7c45411d4114(D, G, _delta_18218, _start_18219, _ok_18232, _condition_18247, finch_size(D, 0), finch_size(D, 1), finch_size(G, 0), finch_size(G, 1))
        _ok_18232 = glam_release!(_ok_18232, glam_args)
        if _condition_18247[]
            _condition_18247 = glam_release!(_condition_18247, glam_args)
            _bucket_18233 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_18234 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_18239 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_18233, _condition_18239, _delta_18218, _start_18219, D, G, ) = kernel_ba62c10fc7744205b7a229bf565946fa(_delta_18218, _start_18219, D, G, _bucket_18233, _remaining_18234, _condition_18239)
            _remaining_18234 = glam_release!(_remaining_18234, glam_args)
            while _condition_18239[]
                _condition_18239 = glam_release!(_condition_18239, glam_args)
                _lo_18236 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_18237 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_18220 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _count_18235 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18238 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_18220, _bucket_18233, _condition_18238, _delta_18218, _hi_18237, _lo_18236, _start_18219, D, G, ) = kernel_07c18d2fb51a40e995123cc36b13af48(_start_18219, _bucket_18233, _delta_18218, D, G, _lo_18236, _hi_18237, _D_frontier_18220, _count_18235, _condition_18238, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_18220, 0), finch_size(_D_frontier_18220, 1))
                _count_18235 = glam_release!(_count_18235, glam_args)
                while _condition_18238[]
                    _condition_18238 = glam_release!(_condition_18238, glam_args)
                    _D_reached_18221 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_18220, 0), finch_size(_D_frontier_18220, 1), ))
                    _count_18235 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_18238 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (_D_frontier_18220, _bucket_18233, _condition_18238, _delta_18218, _hi_18237, _lo_18236, _start_18219, D, G, ) = kernel_77a18279a9d643d3868460d6335843ad(_D_frontier_18220, G, _lo_18236, _hi_18237, D, _bucket_18233, _delta_18218, _start_18219, _D_reached_18221, _count_18235, _condition_18238, finch_size(_D_frontier_18220, 0), finch_size(_D_frontier_18220, 1), finch_size(G, 1), finch_size(_D_reached_18221, 0), finch_size(_D_reached_18221, 1))
                    _D_reached_18221 = glam_release!(_D_reached_18221, glam_args)
                    _count_18235 = glam_release!(_count_18235, glam_args)
                end
                _condition_18238 = glam_release!(_condition_18238, glam_args)
                _remaining_18234 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18239 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_18233, _condition_18239, _delta_18218, _start_18219, D, G, ) = kernel_e4d9cbc2997b4cb5813e5a115b1eaf94(_bucket_18233, D, _start_18219, _delta_18218, G, _remaining_18234, _condition_18239, finch_size(D, 0), finch_size(D, 1))
                _D_frontier_18220 = glam_release!(_D_frontier_18220, glam_args)
                _hi_18237 = glam_release!(_hi_18237, glam_args)
                _lo_18236 = glam_release!(_lo_18236, glam_args)
                _remaining_18234 = glam_release!(_remaining_18234, glam_args)
            end
            _condition_18239 = glam_release!(_condition_18239, glam_args)
            _bucket_18233 = glam_release!(_bucket_18233, glam_args)
            _delta_18218 = glam_release!(_delta_18218, glam_args)
            _start_18219 = glam_release!(_start_18219, glam_args)
        else
            _condition_18247 = glam_release!(_condition_18247, glam_args)
            _G_L_18226 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_18229 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_18240 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_18241 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_18246 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_G_H_18229, _G_L_18226, _bucket_18240, _condition_18246, _delta_18218, _start_18219, D, ) = kernel_b6e20bf338ff47909b649eff2c5574e4(_delta_18218, G, _start_18219, D, _G_L_18226, _G_H_18229, _bucket_18240, _remaining_18241, _condition_18246, finch_size(G, 0), finch_size(G, 1))
            _remaining_18241 = glam_release!(_remaining_18241, glam_args)
            while _condition_18246[]
                _condition_18246 = glam_release!(_condition_18246, glam_args)
                _lo_18243 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_18244 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_frontier_18220 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _count_18242 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18245 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_frontier_18220, _G_H_18229, _G_L_18226, _bucket_18240, _condition_18245, _delta_18218, _hi_18244, _lo_18243, _start_18219, D, ) = kernel_3fda83dbf7ae43809a0e986e8aba5d60(_start_18219, _bucket_18240, _delta_18218, D, _G_H_18229, _G_L_18226, _lo_18243, _hi_18244, _D_frontier_18220, _count_18242, _condition_18245, finch_size(D, 0), finch_size(D, 1), finch_size(_D_frontier_18220, 0), finch_size(_D_frontier_18220, 1))
                _count_18242 = glam_release!(_count_18242, glam_args)
                while _condition_18245[]
                    _condition_18245 = glam_release!(_condition_18245, glam_args)
                    _D_reached_18221 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_frontier_18220, 0), finch_size(_D_frontier_18220, 1), ))
                    _count_18242 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_18245 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (_D_frontier_18220, _G_H_18229, _G_L_18226, _bucket_18240, _condition_18245, _delta_18218, _hi_18244, _lo_18243, _start_18219, D, ) = kernel_be4128de33fa4aa8bc8561882c786257(_D_frontier_18220, _G_L_18226, _lo_18243, _hi_18244, D, _G_H_18229, _bucket_18240, _delta_18218, _start_18219, _D_reached_18221, _count_18242, _condition_18245, finch_size(_D_frontier_18220, 0), finch_size(_D_frontier_18220, 1), finch_size(_G_L_18226, 1), finch_size(_D_reached_18221, 0), finch_size(_D_reached_18221, 1))
                    _D_reached_18221 = glam_release!(_D_reached_18221, glam_args)
                    _count_18242 = glam_release!(_count_18242, glam_args)
                end
                _condition_18245 = glam_release!(_condition_18245, glam_args)
                _D_frontier_18220 = glam_release!(_D_frontier_18220, glam_args)
                _D_frontier_18220 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_18221 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_18241 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_18246 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_G_H_18229, _G_L_18226, _bucket_18240, _condition_18246, _delta_18218, _start_18219, D, ) = kernel_311117e4b6fe4d9baeb4159ba7c6b138(D, _lo_18243, _hi_18244, _G_H_18229, _bucket_18240, _start_18219, _delta_18218, _G_L_18226, _D_frontier_18220, _D_reached_18221, _remaining_18241, _condition_18246, finch_size(D, 0), finch_size(D, 1), finch_size(_G_H_18229, 1), finch_size(_D_frontier_18220, 0), finch_size(_D_frontier_18220, 1), finch_size(_D_reached_18221, 0), finch_size(_D_reached_18221, 1))
                _D_frontier_18220 = glam_release!(_D_frontier_18220, glam_args)
                _D_reached_18221 = glam_release!(_D_reached_18221, glam_args)
                _hi_18244 = glam_release!(_hi_18244, glam_args)
                _lo_18243 = glam_release!(_lo_18243, glam_args)
                _remaining_18241 = glam_release!(_remaining_18241, glam_args)
            end
            _condition_18246 = glam_release!(_condition_18246, glam_args)
            _G_H_18229 = glam_release!(_G_H_18229, glam_args)
            _G_L_18226 = glam_release!(_G_L_18226, glam_args)
            _bucket_18240 = glam_release!(_bucket_18240, glam_args)
            _delta_18218 = glam_release!(_delta_18218, glam_args)
            _start_18219 = glam_release!(_start_18219, glam_args)
        end
    else
        _condition_18249 = glam_release!(_condition_18249, glam_args)
        _changed_18250 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_18250, D, G, ) = kernel_a70b151a48f94f9eb0bb99db9e7a3bd5(D, G, _changed_18250)
        while _changed_18250[]
            _changed_18250 = glam_release!(_changed_18250, glam_args)
            _D_prev_18251 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_18250 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_changed_18250, D, G, ) = kernel_f97ec0ff87734bc99220afcee98d2bb1(D, G, _D_prev_18251, D_new, _changed_18250, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _D_prev_18251 = glam_release!(_D_prev_18251, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_18250 = glam_release!(_changed_18250, glam_args)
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
