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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#15274 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#15274, G, source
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#15301 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#15301, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_020e122a35bb444ba101d291422dfc0b(v0,v1,v2,v3)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= true
        return v3,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#15278 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#15276, #init_arg#15278, D, G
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

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#15280 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#15276, #init_arg#15280, D, G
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

# block kernel 4
# arguments: ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#15294 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15277_alt#15279, ##active#15277_in_dense#15281, #D_prev#15276, #changed#15294, D, G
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

# block kernel 5
# arguments: #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#15287 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15277_alt#15279, ##active#15277_in_dense#15281, #D_prev#15276, #active#15277, #changed#15287, D, G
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

# block kernel 6
# arguments: #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15276_prev#15288 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#15276_prev#15288, ##active#15277_alt#15279, ##active#15277_in_dense#15281, #D_prev#15276, #active#15277, D, G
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

# block kernel 7
# arguments: #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15276_prev#15288 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_nnz#15284 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#15277_to_sparse#15283 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15276_prev#15288, ##active#15277_alt#15279, ##active#15277_to_sparse#15283, ##active#15277_use_dense#15282, #D_prev#15276, #active#15277, D, G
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

# block kernel 8
# arguments: #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15276_prev#15288 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#15276_prev#15288, ##active#15277_alt#15279, ##active#15277_use_dense#15282, #D_prev#15276, #active#15277, D, G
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

# block kernel 9
# arguments: #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15276_prev#15288 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#15276_prev#15288, ##active#15277_alt#15279, #D_prev#15276, #active#15277, D, G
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

# block kernel 10
# arguments: ##active#15277_stored#15285 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15276_prev#15288 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15276_prev#15288, ##active#15277_alt#15279, ##active#15277_use_dense#15282, #D_prev#15276, #active#15277, D, G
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

# block kernel 11
# arguments: ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15276_prev#15288 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#15276_prev#15288, ##active#15277_alt#15279, ##active#15277_use_dense#15282, #D_prev#15276, #active#15277, D, G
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

# block kernel 12
# arguments: ##active#15277_use_dense#15282 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#15276_prev#15288 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#15276_prev#15288, ##active#15277_alt#15279, ##active#15277_in_dense#15281, ##active#15277_use_dense#15282, #D_prev#15276, #active#15277, D, G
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

# block kernel 13
# arguments: #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15276_prev#15288 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#15276_prev#15288, ##active#15277_alt#15279, ##active#15277_in_dense#15281, #D_prev#15276, #active#15277, D, D_new, G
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

# block kernel 14
# arguments: ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15276_prev#15288 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_prev#15276_prev#15288, ##active#15277_alt#15279, ##active#15277_in_dense#15281, #D_prev#15276, #active#15277, D, D_new, G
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

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#15276 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#15276_prev#15288 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_alt#15279 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#15277 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#15276_changed#15290 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#15293 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#15287 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15277_alt#15279, ##active#15277_in_dense#15281, #D_prev#15276, #active#15277, #changed#15287, D, G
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

# block kernel 16
# arguments: ##active#15277_in_dense#15281 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#15277_in_alt#15286 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#15277_in_alt#15286, D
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

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1)))

function sssp(G, source)
    local _init_arg_15274, D, _changed_15301, _D_prev_15276, _init_arg_15278, _active_15277, D_new, _init_arg_15280, __active_15277_alt_15279, __active_15277_in_dense_15281, _changed_15294, _changed_15287, __D_prev_15276_prev_15288, __active_15277_nnz_15284, __active_15277_use_dense_15282, __active_15277_to_sparse_15283, __active_15277_stored_15285, __D_prev_15276_changed_15290, _D_changed_15293, __active_15277_in_alt_15286
    glam_args = (G, source, )
    _init_arg_15274 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_15274, G, source, ) = kernel_f712bec0009e4f94b21c5aa714e3641d(G, source, _init_arg_15274)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15274[]))), Int(_init_arg_15274[])))
    _init_arg_15274 = glam_release!(_init_arg_15274, glam_args)
    _changed_15301 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_15301, D, G, ) = kernel_020e122a35bb444ba101d291422dfc0b(D, source, G, _changed_15301)
    while _changed_15301[]
        _changed_15301 = glam_release!(_changed_15301, glam_args)
        _D_prev_15276 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_15278 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_15276, _init_arg_15278, D, G, ) = kernel_f685a3a5cc0e4953bf50071f86f40486(D, G, _D_prev_15276, _init_arg_15278, finch_size(D, 0))
        _active_15277 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15278[]))), Int(_init_arg_15278[])))
        _init_arg_15278 = glam_release!(_init_arg_15278, glam_args)
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_15280 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_15276, _init_arg_15280, D, G, ) = kernel_c2cf799502e84957aca8c150ec587e46(D, G, _active_15277, _D_prev_15276, D_new, _init_arg_15280, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        _active_15277 = glam_release!(_active_15277, glam_args)
        D_new = glam_release!(D_new, glam_args)
        __active_15277_alt_15279 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_15280[]))), Int(_init_arg_15280[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_15280[])), Finch.PlusOneVector(Int64[])))
        _init_arg_15280 = glam_release!(_init_arg_15280, glam_args)
        __active_15277_in_dense_15281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _changed_15294 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_15277_alt_15279, __active_15277_in_dense_15281, _D_prev_15276, _changed_15294, D, G, ) = kernel_779b713ca7bf4e7c843db8b3dcbe0155(__active_15277_alt_15279, _D_prev_15276, D, G, __active_15277_in_dense_15281, _changed_15294)
        while _changed_15294[]
            _changed_15294 = glam_release!(_changed_15294, glam_args)
            _active_15277 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_15276, 0), ))
            D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_15276, 0), ))
            _changed_15287 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_15277_alt_15279, __active_15277_in_dense_15281, _D_prev_15276, _active_15277, _changed_15287, D, G, ) = kernel_924b5b8938a14abd90e0609972ff422f(_D_prev_15276, D, G, __active_15277_alt_15279, __active_15277_in_dense_15281, _active_15277, D_new, _changed_15287, finch_size(_D_prev_15276, 0), finch_size(G, 1), finch_size(_active_15277, 0), finch_size(D_new, 0))
            D_new = glam_release!(D_new, glam_args)
            while _changed_15287[]
                _changed_15287 = glam_release!(_changed_15287, glam_args)
                __D_prev_15276_prev_15288 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_15276, 0), ))
                (__D_prev_15276_prev_15288, __active_15277_alt_15279, __active_15277_in_dense_15281, _D_prev_15276, _active_15277, D, G, ) = kernel_0d04ba3e21574ec5a4c5f61536ab7b0c(_D_prev_15276, __active_15277_alt_15279, __active_15277_in_dense_15281, _active_15277, D, G, __D_prev_15276_prev_15288, finch_size(_D_prev_15276, 0))
                if __active_15277_in_dense_15281[]
                    __active_15277_in_dense_15281 = glam_release!(__active_15277_in_dense_15281, glam_args)
                    _active_15277 = glam_release!(_active_15277, glam_args)
                    _active_15277 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_15276, 0), ))
                    __active_15277_nnz_15284 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_15277_use_dense_15282 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_15277_to_sparse_15283 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_15276_prev_15288, __active_15277_alt_15279, __active_15277_to_sparse_15283, __active_15277_use_dense_15282, _D_prev_15276, _active_15277, D, G, ) = kernel_8ec828afa76d4f519123bf4d413aad29(_D_prev_15276, D, __D_prev_15276_prev_15288, __active_15277_alt_15279, G, _active_15277, __active_15277_nnz_15284, __active_15277_use_dense_15282, __active_15277_to_sparse_15283, finch_size(_D_prev_15276, 0), finch_size(_active_15277, 0))
                    __active_15277_nnz_15284 = glam_release!(__active_15277_nnz_15284, glam_args)
                    if __active_15277_to_sparse_15283[]
                        __active_15277_to_sparse_15283 = glam_release!(__active_15277_to_sparse_15283, glam_args)
                        __active_15277_alt_15279 = glam_release!(__active_15277_alt_15279, glam_args)
                        __active_15277_alt_15279 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_active_15277, 0), ))
                        (__D_prev_15276_prev_15288, __active_15277_alt_15279, __active_15277_use_dense_15282, _D_prev_15276, _active_15277, D, G, ) = kernel_bf436a4f9ff240879ae538809c337bad(_active_15277, __D_prev_15276_prev_15288, __active_15277_use_dense_15282, _D_prev_15276, D, G, __active_15277_alt_15279, finch_size(_active_15277, 0))
                    else
                        __active_15277_to_sparse_15283 = glam_release!(__active_15277_to_sparse_15283, glam_args)
                    end
                else
                    __active_15277_in_dense_15281 = glam_release!(__active_15277_in_dense_15281, glam_args)
                    __active_15277_alt_15279 = glam_release!(__active_15277_alt_15279, glam_args)
                    __active_15277_alt_15279 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_15276, 0), ))
                    (__D_prev_15276_prev_15288, __active_15277_alt_15279, _D_prev_15276, _active_15277, D, G, ) = kernel_8ee79528b5e64cd496aa46c775db2dc5(_D_prev_15276, D, __D_prev_15276_prev_15288, _active_15277, G, __active_15277_alt_15279, finch_size(_D_prev_15276, 0))
                    __active_15277_stored_15285 = glam_dimension_size(__active_15277_alt_15279, 0)
                    __active_15277_use_dense_15282 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_15276_prev_15288, __active_15277_alt_15279, __active_15277_use_dense_15282, _D_prev_15276, _active_15277, D, G, ) = kernel_b92503c09bdf43c59882ac4206228101(__active_15277_stored_15285, __active_15277_alt_15279, __D_prev_15276_prev_15288, _D_prev_15276, _active_15277, D, G, __active_15277_use_dense_15282)
                    __active_15277_stored_15285 = glam_release!(__active_15277_stored_15285, glam_args)
                    if __active_15277_use_dense_15282[]
                        _active_15277 = glam_release!(_active_15277, glam_args)
                        _active_15277 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__active_15277_alt_15279, 0), ))
                        (__D_prev_15276_prev_15288, __active_15277_alt_15279, __active_15277_use_dense_15282, _D_prev_15276, _active_15277, D, G, ) = kernel_238b0e76e6344a89ad70bae23e6d6bba(__active_15277_alt_15279, __D_prev_15276_prev_15288, __active_15277_use_dense_15282, _D_prev_15276, D, G, _active_15277, finch_size(__active_15277_alt_15279, 0))
                    end
                end
                __active_15277_in_dense_15281 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_prev_15276_prev_15288, __active_15277_alt_15279, __active_15277_in_dense_15281, __active_15277_use_dense_15282, _D_prev_15276, _active_15277, D, G, ) = kernel_352499299b8a4f04af19b32656aef699(__active_15277_use_dense_15282, __D_prev_15276_prev_15288, __active_15277_alt_15279, _D_prev_15276, _active_15277, D, G, __active_15277_in_dense_15281)
                if __active_15277_use_dense_15282[]
                    __active_15277_use_dense_15282 = glam_release!(__active_15277_use_dense_15282, glam_args)
                    D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                    (__D_prev_15276_prev_15288, __active_15277_alt_15279, __active_15277_in_dense_15281, _D_prev_15276, _active_15277, D, D_new, G, ) = kernel_aa6ddababca9421588c1b1177ff432e7(_active_15277, D, _D_prev_15276, G, __D_prev_15276_prev_15288, __active_15277_alt_15279, __active_15277_in_dense_15281, D_new, finch_size(_active_15277, 0), finch_size(G, 1))
                else
                    __active_15277_use_dense_15282 = glam_release!(__active_15277_use_dense_15282, glam_args)
                    D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                    (__D_prev_15276_prev_15288, __active_15277_alt_15279, __active_15277_in_dense_15281, _D_prev_15276, _active_15277, D, D_new, G, ) = kernel_8928540d1b424039a91a1220baeaa387(__active_15277_alt_15279, D, _D_prev_15276, G, __D_prev_15276_prev_15288, __active_15277_in_dense_15281, _active_15277, D_new, finch_size(__active_15277_alt_15279, 0), finch_size(G, 1))
                end
                __D_prev_15276_changed_15290 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_changed_15293 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _changed_15287 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_15277_alt_15279, __active_15277_in_dense_15281, _D_prev_15276, _active_15277, _changed_15287, D, G, ) = kernel_a5521a5adf20480b8c8df43eeba296cd(D, D_new, _D_prev_15276, __D_prev_15276_prev_15288, __active_15277_alt_15279, __active_15277_in_dense_15281, _active_15277, G, __D_prev_15276_changed_15290, _D_changed_15293, _changed_15287, finch_size(D, 0), finch_size(D_new, 0), finch_size(_D_prev_15276, 0))
                __D_prev_15276_changed_15290 = glam_release!(__D_prev_15276_changed_15290, glam_args)
                __D_prev_15276_prev_15288 = glam_release!(__D_prev_15276_prev_15288, glam_args)
                _D_changed_15293 = glam_release!(_D_changed_15293, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_15287 = glam_release!(_changed_15287, glam_args)
            break
        end
        _changed_15294 = glam_release!(_changed_15294, glam_args)
        __active_15277_in_alt_15286 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_15277_in_alt_15286, D, ) = kernel_e2204e7a2ef14c6e9dcf54376976d3f8(__active_15277_in_dense_15281, D, __active_15277_in_alt_15286)
        __active_15277_alt_15279 = glam_release!(__active_15277_alt_15279, glam_args)
        __active_15277_in_dense_15281 = glam_release!(__active_15277_in_dense_15281, glam_args)
        _D_prev_15276 = glam_release!(_D_prev_15276, glam_args)
        _active_15277 = glam_release!(_active_15277, glam_args)
        if __active_15277_in_alt_15286[]
            __active_15277_in_alt_15286 = glam_release!(__active_15277_in_alt_15286, glam_args)
        else
            __active_15277_in_alt_15286 = glam_release!(__active_15277_in_alt_15286, glam_args)
        end
        break
    end
    _changed_15301 = glam_release!(_changed_15301, glam_args)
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
