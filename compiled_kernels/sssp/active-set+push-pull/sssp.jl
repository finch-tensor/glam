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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#15346 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#15346, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_c605fab1e333455c9bd5cc36335fa2eb(v0,v1,v2)
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#15386 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#15386, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2ff1bd9026514163a6ec34f931e40a0f(v0,v1,v2,v3)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v3[] <<Finch.initwrite(false)>>= true
        return v3,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#15350 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#15348, #init_arg#15350, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = 1
    Finch.@finch_kernel function kernel_bf11fb0b197d4bbb9426de3923aa4157(v0,v1,v2,v3,v4)
        v2 .= Inf
        for v8 = 1:v4
            v2[v8] <<Finch.initwrite(Inf)>>= v0[v8]
        end
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v3,v0,v1
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#15352 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#15348, #init_arg#15352, D, G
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
    Finch.@finch_kernel function kernel_c42b31bc29554a7780ab9eb219fe8a98(v0,v1,v2,v3,v4,v5,v6,v8,v11)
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
        v5[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v3,v5,v0,v1
    end
end)

# block kernel 4
# arguments: ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15349_in_dense#15353 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#15379 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15349_alt#15351, ##active#15349_in_dense#15353, #D_prev#15348, #changed#15379, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0d8386fe47bd4d228a74e66fa861a0cf(v0,v1,v2,v3,v4,v5)
        v4[] <<Finch.initwrite(false)>>= true
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 5
# arguments: #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15349_in_dense#15353 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#15349_alt#15351, ##active#15349_in_dense#15353, #D_prev#15348, #active#15349, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
        v10 = 1
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_3114d657893c40329904a6a3023a72c0(v0,v1,v2,v3,v4,v5,v6,v7,v10,v12,v13)
        v5 .= Inf
        for v14 = 1:v7
            v5[v14] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v14],v1[v14]),v1[v14],Inf)
        end
        for v15 = 1:v12
            if !isequal(v5[v15],Inf)
                v0[v15] := v1[v15]
            end
        end
        v6 .= Inf
        for v16 = 1:v12
            if !isequal(v5[v16],Inf)
                for v17 = 1:v10
                    v6[v17] <<min>>= (v5[v16] + v2[v17,v16])
                end
            end
        end
        for v18 = 1:v13
            v1[v18] <<min>>= v6[v18]
        end
        return v3,v4,v0,v5,v1,v2
    end
end)

# block kernel 6
# arguments: ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15349_in_dense#15353 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#15372 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_in_dense#15353, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, #changed#15372, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d5e262e11c7d4b729f5463b5cb929e2f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 7
# arguments: #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15349_in_dense#15353 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#15348_prev#15373, ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_in_dense#15353, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = 1
    Finch.@finch_kernel function kernel_cced8f0860ff4b51ae72bcff7cfee6ce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v20 = 1:v11
            v10[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        return v10,v1,v2,v3,v4,v0,v5,v6,v7,v8,v9
    end
end)

# block kernel 8
# arguments: #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15349_nnz#15356 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15349_use_dense#15354 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15349_to_sparse#15355 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15348_prev#15373, ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_to_sparse#15355, ##active#15349_use_dense#15354, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_7a0af54a94b64511a5e530fa4ac1c492(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v21)
        v9 .= Inf
        for v22 = 1:v13
            v9[v22] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v22],v1[v22]),v1[v22],Inf)
        end
        v10 .= 0
        for v23 = 1:v21
            v10[] += !isequal(v9[v23],Inf)
        end
        v11[] <<Finch.initwrite(false)>>= (v10[] > (0.1 * finch_size(v9,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v3,v4,v5,v12,v11,v0,v6,v7,v9,v1,v8
    end
end)

# block kernel 9
# arguments: #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_use_dense#15354 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#15348_prev#15373, ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_use_dense#15354, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_c48e040e08b1453188eb7ca36e2849d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v20 = 1:v11
            if !isequal(v0[v20],Inf)
                v10[v20] <<Finch.initwrite(Inf)>>= v0[v20]
            end
        end
        return v1,v2,v3,v10,v4,v5,v6,v7,v0,v8,v9
    end
end)

# block kernel 10
# arguments: #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#15348_prev#15373, ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
    Finch.@finch_kernel function kernel_792e8a6e5a3d42c982ca033760e9da04(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= Inf
        for v19 = 1:v10
            if !isequal(ifelse(!isequal(v0[v19],v1[v19]),v1[v19],Inf),Inf)
                v9[v19] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v19],v1[v19]),v1[v19],Inf)
            end
        end
        return v2,v3,v4,v9,v0,v5,v6,v7,v1,v8
    end
end)

# block kernel 11
# arguments: ##active#15349_stored#15357 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15349_use_dense#15354 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15348_prev#15373, ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_use_dense#15354, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f0b934cdd9d3497d9aeabadc75fdc9b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v1,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 12
# arguments: ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_use_dense#15354 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#15348_prev#15373, ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_use_dense#15354, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = 1
    Finch.@finch_kernel function kernel_5aea04f9a2984bb3b4a4789f4ef58e91(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= Inf
        for v20 = 1:v11
            v10[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 13
# arguments: ##active#15349_use_dense#15354 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15349_in_dense#15353 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15348_prev#15373, ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_in_dense#15353, ##active#15349_use_dense#15354, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_45bad5c7b05740019b52df5d42bea1dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v11,v0,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 14
# arguments: #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15349_in_dense#15353 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#15362 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#15363 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#15364 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15348_prev#15373, ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_in_dense#15353, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, #push_pull_condition#15364, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
    Finch.@finch_kernel function kernel_1b81849eefc543019136ee72c3976a34(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v23 = 1:v14
            if !isequal(v0[v23],Inf)
                v2[v23] := v1[v23]
            end
        end
        v11[] <<Finch.initwrite(0.0)>>= (max(finch_size(v3,0),1) * max(min(finch_size(v0,0),v4[]),1))
        v12[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v5,0)),1) * max(v6[],1))
        v13[] <<Finch.initwrite(false)>>= (v11[] <= v12[])
        return v7,v4,v8,v9,v10,v2,v3,v6,v0,v13,v1,v5
    end
end)

# block kernel 15
# arguments: #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15349_in_dense#15353 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#15864 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#15348_prev#15373, ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_in_dense#15353, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_7b581e73419849528329c7e6438bbca2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v23 = 1:v14
            v12 .= Inf
            for v24 = 1:v13
                v12[] <<min>>= (v0[v24] + v1[v24,v23])
            end
            v11[v23] <<min>>= v12[]
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v0,v9,v11,v10
    end
end)

# block kernel 16
# arguments: #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15349_in_dense#15353 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#15348_prev#15373, ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_in_dense#15353, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_189b310cd83d405399763f4a1dc94e59(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= Inf
        for v22 = 1:v12
            if !isequal(v0[v22],Inf)
                for v23 = 1:v14
                    v11[v23] <<min>>= (v0[v22] + v1[v23,v22])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v1
    end
end)

# block kernel 17
# arguments: ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_in_dense#15353 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#15348_prev#15373, ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_in_dense#15353, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
    Finch.@finch_kernel function kernel_2df59a0adfac44a3bc3116001acd706a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v20 = 1:v11
            if !isequal(v0[v20],Inf)
                v2[v20] := v1[v20]
            end
        end
        return v3,v4,v5,v0,v6,v2,v7,v8,v9,v1,v10
    end
end)

# block kernel 18
# arguments: #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#15349_alt#15351_stored#15366 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15349_in_dense#15353 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#15369 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#15370 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#15371 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15348_prev#15373, ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_in_dense#15353, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, #push_pull_condition#15371, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9e62bff36fef469b9b3edcf6035f6c61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v13[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v5,v6,v2,v7,v8,v9,v0,v4,v10,v14,v11,v3
    end
end)

# block kernel 19
# arguments: ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_in_dense#15353 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#15978 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#15348_prev#15373, ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_in_dense#15353, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_97440033099a44a885fad24723b60f18(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        for v23 = 1:v14
            v12 .= Inf
            for v24 = 1:v13
                v12[] <<min>>= (v0[Finch.follow(v24)] + v1[v24,v23])
            end
            v11[v23] <<min>>= v12[]
        end
        return v2,v3,v4,v0,v5,v6,v1,v7,v8,v9,v11,v10
    end
end)

# block kernel 20
# arguments: ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_in_dense#15353 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#15348_prev#15373, ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_in_dense#15353, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_502f6cb3f0f346b38695ababa2277249(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v11 .= Inf
        for v22 = 1:v12
            if !isequal(v0[v22],Inf)
                for v23 = 1:v14
                    v11[v23] <<min>>= (v0[v22] + v1[v23,v22])
                end
            end
        end
        return v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v1
    end
end)

# block kernel 21
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15348 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15348_prev#15373 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#15359_stored#15360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#15365_stored#15367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15349_alt#15351 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15349_in_dense#15353 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#15359 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#15361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#15349 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15348_changed#15375 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#15378 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#15372 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#15359_stored#15360, ##G_T#15365_stored#15367, ##active#15349_alt#15351, ##active#15349_in_dense#15353, #D_prev#15348, #G_T#15359, #G_stored#15361, #active#15349, #changed#15372, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_92e1f1693cb64c9c8e0d605046151a3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v25 = 1:v16
            v0[v25] <<min>>= v1[v25]
        end
        v12 .= false
        for v26 = 1:v17
            v12[] |= !isequal(v2[v26],v3[v26])
        end
        v13 .= false
        for v27 = 1:v15
            v13[] |= !isequal(v0[v27],v2[v27])
        end
        v14[] <<Finch.initwrite(false)>>= Finch.or(v12[],v13[])
        return v4,v5,v6,v7,v2,v8,v9,v10,v14,v0,v11
    end
end)

# block kernel 22
# arguments: ##active#15349_in_dense#15353 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15349_in_alt#15358 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15349_in_alt#15358, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_640670002f764f0d88f084dd3c6f61a8(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))

function sssp(G, source)
    local _init_arg_15346, D, _changed_15386, _D_prev_15348, _init_arg_15350, _active_15349, D_new, _init_arg_15352, __active_15349_alt_15351, __active_15349_in_dense_15353, _changed_15379, _G_T_15359, _G_stored_15361, __G_T_15359_stored_15360, __G_T_15365_stored_15367, _changed_15372, __D_prev_15348_prev_15373, __active_15349_nnz_15356, __active_15349_use_dense_15354, __active_15349_to_sparse_15355, __active_15349_stored_15357, _push_pull_cost_15362, _push_pull_cost_15363, _push_pull_condition_15364, _short_circuit_15864, ___active_15349_alt_15351_stored_15366, _push_pull_cost_15369, _push_pull_cost_15370, _push_pull_condition_15371, _short_circuit_15978, __D_prev_15348_changed_15375, _D_changed_15378, __active_15349_in_alt_15358
    glam_args = (G, source, )
    _init_arg_15346 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_15346, G, source, ) = kernel_c605fab1e333455c9bd5cc36335fa2eb(G, source, _init_arg_15346)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15346[]))), Int(_init_arg_15346[])))
    _init_arg_15346 = glam_release!(_init_arg_15346, glam_args)
    _changed_15386 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_15386, D, G, ) = kernel_2ff1bd9026514163a6ec34f931e40a0f(D, source, G, _changed_15386)
    while _changed_15386[]
        _changed_15386 = glam_release!(_changed_15386, glam_args)
        _D_prev_15348 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_15350 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_15348, _init_arg_15350, D, G, ) = kernel_bf11fb0b197d4bbb9426de3923aa4157(D, G, _D_prev_15348, _init_arg_15350, finch_size(D, 0))
        _active_15349 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15350[]))), Int(_init_arg_15350[])))
        _init_arg_15350 = glam_release!(_init_arg_15350, glam_args)
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_15352 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_15348, _init_arg_15352, D, G, ) = kernel_c42b31bc29554a7780ab9eb219fe8a98(D, G, _active_15349, _D_prev_15348, D_new, _init_arg_15352, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        _active_15349 = glam_release!(_active_15349, glam_args)
        D_new = glam_release!(D_new, glam_args)
        __active_15349_alt_15351 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15352[]))), Int(_init_arg_15352[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_15352[])), Finch.PlusOneVector(Int64[])))
        _init_arg_15352 = glam_release!(_init_arg_15352, glam_args)
        __active_15349_in_dense_15353 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _changed_15379 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _changed_15379, D, G, ) = kernel_0d8386fe47bd4d228a74e66fa861a0cf(__active_15349_alt_15351, _D_prev_15348, D, G, __active_15349_in_dense_15353, _changed_15379)
        while _changed_15379[]
            _changed_15379 = glam_release!(_changed_15379, glam_args)
            _active_15349 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_15348, 0), ))
            D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_15348, 0), ))
            (__active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _active_15349, D, G, ) = kernel_3114d657893c40329904a6a3023a72c0(_D_prev_15348, D, G, __active_15349_alt_15351, __active_15349_in_dense_15353, _active_15349, D_new, finch_size(_D_prev_15348, 0), finch_size(G, 1), finch_size(_active_15349, 0), finch_size(D_new, 0))
            D_new = glam_release!(D_new, glam_args)
            _G_T_15359 = glam_transpose(G, (1, 0,))
            _G_stored_15361 = glam_dimension_size(G, 1)
            __G_T_15359_stored_15360 = glam_dimension_size(_G_T_15359, 1)
            __G_T_15365_stored_15367 = glam_dimension_size(_G_T_15359, 1)
            _changed_15372 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, _changed_15372, D, G, ) = kernel_d5e262e11c7d4b729f5463b5cb929e2f(__G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, G, _changed_15372)
            while _changed_15372[]
                _changed_15372 = glam_release!(_changed_15372, glam_args)
                __D_prev_15348_prev_15373 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_15348, 0), ))
                (__D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, G, ) = kernel_cced8f0860ff4b51ae72bcff7cfee6ce(_D_prev_15348, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _G_T_15359, _G_stored_15361, _active_15349, D, G, __D_prev_15348_prev_15373, finch_size(_D_prev_15348, 0))
                if __active_15349_in_dense_15353[]
                    __active_15349_in_dense_15353 = glam_release!(__active_15349_in_dense_15353, glam_args)
                    _active_15349 = glam_release!(_active_15349, glam_args)
                    _active_15349 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_15348, 0), ))
                    __active_15349_nnz_15356 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_15349_use_dense_15354 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_15349_to_sparse_15355 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_to_sparse_15355, __active_15349_use_dense_15354, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, G, ) = kernel_7a0af54a94b64511a5e530fa4ac1c492(_D_prev_15348, D, __D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, _G_T_15359, _G_stored_15361, G, _active_15349, __active_15349_nnz_15356, __active_15349_use_dense_15354, __active_15349_to_sparse_15355, finch_size(_D_prev_15348, 0), finch_size(_active_15349, 0))
                    __active_15349_nnz_15356 = glam_release!(__active_15349_nnz_15356, glam_args)
                    if __active_15349_to_sparse_15355[]
                        __active_15349_to_sparse_15355 = glam_release!(__active_15349_to_sparse_15355, glam_args)
                        __active_15349_alt_15351 = glam_release!(__active_15349_alt_15351, glam_args)
                        __active_15349_alt_15351 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_active_15349, 0), ))
                        (__D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_use_dense_15354, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, G, ) = kernel_c48e040e08b1453188eb7ca36e2849d0(_active_15349, __D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_use_dense_15354, _D_prev_15348, _G_T_15359, _G_stored_15361, D, G, __active_15349_alt_15351, finch_size(_active_15349, 0))
                    else
                        __active_15349_to_sparse_15355 = glam_release!(__active_15349_to_sparse_15355, glam_args)
                    end
                else
                    __active_15349_in_dense_15353 = glam_release!(__active_15349_in_dense_15353, glam_args)
                    __active_15349_alt_15351 = glam_release!(__active_15349_alt_15351, glam_args)
                    __active_15349_alt_15351 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_15348, 0), ))
                    (__D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, G, ) = kernel_792e8a6e5a3d42c982ca033760e9da04(_D_prev_15348, D, __D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, _G_T_15359, _G_stored_15361, _active_15349, G, __active_15349_alt_15351, finch_size(_D_prev_15348, 0))
                    __active_15349_stored_15357 = glam_dimension_size(__active_15349_alt_15351, 0)
                    __active_15349_use_dense_15354 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_use_dense_15354, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, G, ) = kernel_f0b934cdd9d3497d9aeabadc75fdc9b0(__active_15349_stored_15357, __active_15349_alt_15351, __D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, G, __active_15349_use_dense_15354)
                    __active_15349_stored_15357 = glam_release!(__active_15349_stored_15357, glam_args)
                    if __active_15349_use_dense_15354[]
                        _active_15349 = glam_release!(_active_15349, glam_args)
                        _active_15349 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__active_15349_alt_15351, 0), ))
                        (__D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_use_dense_15354, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, G, ) = kernel_5aea04f9a2984bb3b4a4789f4ef58e91(__active_15349_alt_15351, __D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_use_dense_15354, _D_prev_15348, _G_T_15359, _G_stored_15361, D, G, _active_15349, finch_size(__active_15349_alt_15351, 0))
                    end
                end
                __active_15349_in_dense_15353 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, __active_15349_use_dense_15354, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, G, ) = kernel_45bad5c7b05740019b52df5d42bea1dd(__active_15349_use_dense_15354, __D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, G, __active_15349_in_dense_15353)
                if __active_15349_use_dense_15354[]
                    __active_15349_use_dense_15354 = glam_release!(__active_15349_use_dense_15354, glam_args)
                    _push_pull_cost_15362 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_15363 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_condition_15364 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, _push_pull_condition_15364, D, G, ) = kernel_1b81849eefc543019136ee72c3976a34(_active_15349, D, _D_prev_15348, _G_T_15359, __G_T_15359_stored_15360, G, _G_stored_15361, __D_prev_15348_prev_15373, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _push_pull_cost_15362, _push_pull_cost_15363, _push_pull_condition_15364, finch_size(_active_15349, 0))
                    _push_pull_cost_15362 = glam_release!(_push_pull_cost_15362, glam_args)
                    _push_pull_cost_15363 = glam_release!(_push_pull_cost_15363, glam_args)
                    if _push_pull_condition_15364[]
                        _push_pull_condition_15364 = glam_release!(_push_pull_condition_15364, glam_args)
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_15359, 0), ))
                        _short_circuit_15864 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, D_new, G, ) = kernel_7b581e73419849528329c7e6438bbca2(_active_15349, _G_T_15359, __D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _G_stored_15361, D, G, D_new, _short_circuit_15864, finch_size(_active_15349, 0), finch_size(_G_T_15359, 0))
                        _short_circuit_15864 = glam_release!(_short_circuit_15864, glam_args)
                    else
                        _push_pull_condition_15364 = glam_release!(_push_pull_condition_15364, glam_args)
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (__D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, D_new, G, ) = kernel_189b310cd83d405399763f4a1dc94e59(_active_15349, G, __D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _G_T_15359, _G_stored_15361, D, D_new, finch_size(_active_15349, 0), finch_size(G, 1))
                    end
                else
                    __active_15349_use_dense_15354 = glam_release!(__active_15349_use_dense_15354, glam_args)
                    (__D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, G, ) = kernel_2df59a0adfac44a3bc3116001acd706a(__active_15349_alt_15351, D, _D_prev_15348, __D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_in_dense_15353, _G_T_15359, _G_stored_15361, _active_15349, G, finch_size(__active_15349_alt_15351, 0))
                    ___active_15349_alt_15351_stored_15366 = glam_dimension_size(__active_15349_alt_15351, 0)
                    _push_pull_cost_15369 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_15370 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_condition_15371 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, _push_pull_condition_15371, D, G, ) = kernel_9e62bff36fef469b9b3edcf6035f6c61(_G_T_15359, ___active_15349_alt_15351_stored_15366, __G_T_15365_stored_15367, G, _G_stored_15361, __D_prev_15348_prev_15373, __G_T_15359_stored_15360, __active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _active_15349, D, _push_pull_cost_15369, _push_pull_cost_15370, _push_pull_condition_15371)
                    ___active_15349_alt_15351_stored_15366 = glam_release!(___active_15349_alt_15351_stored_15366, glam_args)
                    _push_pull_cost_15369 = glam_release!(_push_pull_cost_15369, glam_args)
                    _push_pull_cost_15370 = glam_release!(_push_pull_cost_15370, glam_args)
                    if _push_pull_condition_15371[]
                        _push_pull_condition_15371 = glam_release!(_push_pull_condition_15371, glam_args)
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_15359, 0), ))
                        _short_circuit_15978 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, D_new, G, ) = kernel_97440033099a44a885fad24723b60f18(__active_15349_alt_15351, _G_T_15359, __D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_in_dense_15353, _D_prev_15348, _G_stored_15361, _active_15349, D, G, D_new, _short_circuit_15978, finch_size(__active_15349_alt_15351, 0), finch_size(_G_T_15359, 0))
                        _short_circuit_15978 = glam_release!(_short_circuit_15978, glam_args)
                    else
                        _push_pull_condition_15371 = glam_release!(_push_pull_condition_15371, glam_args)
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (__D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, D_new, G, ) = kernel_502f6cb3f0f346b38695ababa2277249(__active_15349_alt_15351, G, __D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_in_dense_15353, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, D, D_new, finch_size(__active_15349_alt_15351, 0), finch_size(G, 1))
                    end
                end
                __D_prev_15348_changed_15375 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_changed_15378 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _changed_15372 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _D_prev_15348, _G_T_15359, _G_stored_15361, _active_15349, _changed_15372, D, G, ) = kernel_92e1f1693cb64c9c8e0d605046151a3f(D, D_new, _D_prev_15348, __D_prev_15348_prev_15373, __G_T_15359_stored_15360, __G_T_15365_stored_15367, __active_15349_alt_15351, __active_15349_in_dense_15353, _G_T_15359, _G_stored_15361, _active_15349, G, __D_prev_15348_changed_15375, _D_changed_15378, _changed_15372, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_15348, 0))
                __D_prev_15348_changed_15375 = glam_release!(__D_prev_15348_changed_15375, glam_args)
                __D_prev_15348_prev_15373 = glam_release!(__D_prev_15348_prev_15373, glam_args)
                _D_changed_15378 = glam_release!(_D_changed_15378, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_15372 = glam_release!(_changed_15372, glam_args)
            break
        end
        _changed_15379 = glam_release!(_changed_15379, glam_args)
        __active_15349_in_alt_15358 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_15349_in_alt_15358, D, ) = kernel_640670002f764f0d88f084dd3c6f61a8(__active_15349_in_dense_15353, D, __active_15349_in_alt_15358)
        __active_15349_alt_15351 = glam_release!(__active_15349_alt_15351, glam_args)
        __active_15349_in_dense_15353 = glam_release!(__active_15349_in_dense_15353, glam_args)
        _D_prev_15348 = glam_release!(_D_prev_15348, glam_args)
        _active_15349 = glam_release!(_active_15349, glam_args)
        if __active_15349_in_alt_15358[]
            __active_15349_in_alt_15358 = glam_release!(__active_15349_in_alt_15358, glam_args)
        else
            __active_15349_in_alt_15358 = glam_release!(__active_15349_in_alt_15358, glam_args)
        end
        break
    end
    _changed_15386 = glam_release!(_changed_15386, glam_args)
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
