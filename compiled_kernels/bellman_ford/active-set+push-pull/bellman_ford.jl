module Glam_bellman_ford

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#14435 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#14435, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_aa1b9db5a33a4cb192a0173c0247bd64(v0,v1,v2)
        v2 .= 0
        v2[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v2,v0,v1
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#14436 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#14436, D, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_6a9c20a60b0e459fbd81f1a5ac0da04d(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v3,v1,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#14439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#14439, D, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_263c4d14d39e46c79e803e64db9ec96a(v0,v1,v2,v3,v4,v5,v6)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= Finch.and(v5[],(v4[] < finch_size(v2,0)))
        return v6,v0,v2,v3,v5,v1,v4
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#14443 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#14443, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = 1
    Finch.@finch_kernel function kernel_576973c7b0a146d492c2ce2837914971(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= Inf
        for v12 = 1:v7
            v5[v12] <<Finch.initwrite(Inf)>>= v0[v12]
        end
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v6,v0,v5,v1,v2,v3,v4
    end
end)

# block kernel 4
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#14439 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#14445 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#14439, #init_arg#14445, D, D_prev, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
        v13 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_7920801eef0940aa93d4e5860f9bfcbb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13,v17)
        v7 .= Inf
        for v18 = 1:v11
            if !isequal(v0[v18],Inf)
                for v19 = 1:v13
                    v7[v19] <<min>>= (v0[v18] + v1[v19,v18])
                end
            end
        end
        for v20 = 1:v17
            v0[v20] <<min>>= v7[v20]
        end
        v8 .= false
        for v21 = 1:v11
            v8[] |= !isequal(v0[v21],v2[v21])
        end
        v3[] += 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= Finch.and(v8[],(v3[] < finch_size(v1,0)))
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v4,0)
        return v9,v10,v0,v2,v1,v5,v8,v6,v3
    end
end)

# block kernel 5
# arguments: ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #condition#14439 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#14442_in_dense#14446 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14442_alt#14444, ##active#14442_in_dense#14446, #condition#14439, D, D_prev, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b14521217e1c4a759b4aedcc528a526e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 6
# arguments: D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14442_in_dense#14446 :: FiberTensorFType(ElementLevelFType(fv=False)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#14439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14442_alt#14444, ##active#14442_in_dense#14446, #active#14442, #condition#14439, D, D_prev, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v15 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_3feded2e298b4ffc923c4bbc7ae23a75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15,v18,v19)
        v8 .= Inf
        for v20 = 1:v12
            v8[v20] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v20],v1[v20]),v1[v20],Inf)
        end
        for v21 = 1:v18
            if !isequal(v8[v21],Inf)
                v0[v21] := v1[v21]
            end
        end
        v9 .= Inf
        for v22 = 1:v18
            if !isequal(v8[v22],Inf)
                for v23 = 1:v15
                    v9[v23] <<min>>= (v8[v22] + v2[v23,v22])
                end
            end
        end
        for v24 = 1:v19
            v1[v24] <<min>>= v9[v24]
        end
        v10 .= false
        for v25 = 1:v13
            v10[] |= !isequal(v1[v25],v0[v25])
        end
        v3[] += 1
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= Finch.and(v10[],(v3[] < finch_size(v2,0)))
        return v4,v5,v8,v11,v1,v0,v2,v6,v10,v7,v3
    end
end)

# block kernel 7
# arguments: D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#14452_stored#14453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14458_stored#14460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#14452 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#14454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#14442_nnz#14449 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#14442_use_dense#14447 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#14442_to_sparse#14448 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#14452_stored#14453, ##G_T#14458_stored#14460, ##active#14442_alt#14444, ##active#14442_to_sparse#14448, ##active#14442_use_dense#14447, #G_T#14452, #G_stored#14454, #active#14442, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_8392c24e19e94d1eb3ce0fc47e066272(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v23)
        v11 .= Inf
        for v24 = 1:v15
            v11[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v24],v1[v24]),v1[v24],Inf)
        end
        v12 .= 0
        for v25 = 1:v23
            v12[] += !isequal(v11[v25],Inf)
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > (0.1 * finch_size(v11,0)))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v2,v3,v4,v14,v13,v5,v6,v11,v1,v0,v7,v8,v9,v10
    end
end)

# block kernel 8
# arguments: #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#14452_stored#14453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14458_stored#14460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14442_use_dense#14447 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#14452 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#14454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#14452_stored#14453, ##G_T#14458_stored#14460, ##active#14442_alt#14444, ##active#14442_use_dense#14447, #G_T#14452, #G_stored#14454, #active#14442, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_b489d7ea1d5b4a1783ba7bcf800fd425(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
            end
        end
        return v1,v2,v12,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 9
# arguments: D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#14452_stored#14453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14458_stored#14460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#14452 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#14454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#14452_stored#14453, ##G_T#14458_stored#14460, ##active#14442_alt#14444, #G_T#14452, #G_stored#14454, #active#14442, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = 1
    Finch.@finch_kernel function kernel_29e82227814e48468c594ee9a49b4cd1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v21 = 1:v12
            if !isequal(ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf),Inf)
                v11[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v21],v1[v21]),v1[v21],Inf)
            end
        end
        return v2,v3,v11,v4,v5,v6,v1,v0,v7,v8,v9,v10
    end
end)

# block kernel 10
# arguments: ##active#14442_stored#14450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#14452_stored#14453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14458_stored#14460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#14452 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#14454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#14442_use_dense#14447 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#14452_stored#14453, ##G_T#14458_stored#14460, ##active#14442_alt#14444, ##active#14442_use_dense#14447, #G_T#14452, #G_stored#14454, #active#14442, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_82ce8e98878c484ca6c7dbba9a8aaf2c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v1,v13,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 11
# arguments: ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_T#14452_stored#14453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14458_stored#14460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14442_use_dense#14447 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#14452 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#14454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#14452_stored#14453, ##G_T#14458_stored#14460, ##active#14442_alt#14444, ##active#14442_use_dense#14447, #G_T#14452, #G_stored#14454, #active#14442, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = 1
    Finch.@finch_kernel function kernel_8258027baecf44cdb989a378249d7c1d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v22 = 1:v13
            v12[v22] <<Finch.initwrite(Inf)>>= v0[v22]
        end
        return v1,v2,v0,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 12
# arguments: ##active#14442_use_dense#14447 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#14452_stored#14453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14458_stored#14460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#14452 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#14454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#14442_in_dense#14446 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#14452_stored#14453, ##G_T#14458_stored#14460, ##active#14442_alt#14444, ##active#14442_in_dense#14446, ##active#14442_use_dense#14447, #G_T#14452, #G_stored#14454, #active#14442, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_32f0939dec1a45118585db0d5b2c50ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 13
# arguments: #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14452 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#14452_stored#14453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#14454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14458_stored#14460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14442_in_dense#14446 :: FiberTensorFType(ElementLevelFType(fv=False)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#14455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#14456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#14457 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#14452_stored#14453, ##G_T#14458_stored#14460, ##active#14442_alt#14444, ##active#14442_in_dense#14446, #G_T#14452, #G_stored#14454, #active#14442, #push_pull_condition#14457, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
    Finch.@finch_kernel function kernel_f1b0756c1b454439ba2fb4a3dd70e1f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v25 = 1:v16
            if !isequal(v0[v25],Inf)
                v2[v25] := v1[v25]
            end
        end
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (max(finch_size(v3,0),1) * max(min(finch_size(v0,0),v4[]),1))
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v5,0)),1) * max(v6[],1))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v13[] <= v14[])
        return v4,v7,v8,v9,v3,v6,v0,v15,v1,v2,v5,v10,v11,v12
    end
end)

# block kernel 14
# arguments: #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#14452 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#14452_stored#14453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14458_stored#14460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14442_in_dense#14446 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#14454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#14980 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#14452_stored#14453, ##G_T#14458_stored#14460, ##active#14442_alt#14444, ##active#14442_in_dense#14446, #G_T#14452, #G_stored#14454, #active#14442, D, D_new, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.ShortCircuitScalar{Inf, Float64}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_d689b26fac3443c2bbb4231ffa3f3893(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= Inf
        for v25 = 1:v16
            v14 .= Inf
            for v26 = 1:v15
                v14[] <<min>>= (v0[v26] + v1[v26,v25])
            end
            v13[v25] <<min>>= v14[]
        end
        return v2,v3,v4,v5,v1,v6,v0,v7,v13,v8,v9,v10,v11,v12
    end
end)

# block kernel 15
# arguments: #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#14452_stored#14453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14458_stored#14460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14442_in_dense#14446 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#14452 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#14454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#14452_stored#14453, ##G_T#14458_stored#14460, ##active#14442_alt#14444, ##active#14442_in_dense#14446, #G_T#14452, #G_stored#14454, #active#14442, D, D_new, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_c096eb84600447e3ad55887c33910f2e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= Inf
        for v24 = 1:v14
            if !isequal(v0[v24],Inf)
                for v25 = 1:v16
                    v13[v25] <<min>>= (v0[v24] + v1[v25,v24])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v0,v8,v13,v9,v1,v10,v11,v12
    end
end)

# block kernel 16
# arguments: ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#14452_stored#14453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14458_stored#14460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14442_in_dense#14446 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#14452 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#14454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#14452_stored#14453, ##G_T#14458_stored#14460, ##active#14442_alt#14444, ##active#14442_in_dense#14446, #G_T#14452, #G_stored#14454, #active#14442, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = 1
    Finch.@finch_kernel function kernel_3206d41ba35f4aa98a06fedaa885798c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v22 = 1:v13
            if !isequal(v0[v22],Inf)
                v2[v22] := v1[v22]
            end
        end
        return v3,v4,v0,v5,v6,v7,v8,v1,v2,v9,v10,v11,v12
    end
end)

# block kernel 17
# arguments: #G_T#14452 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#14442_alt#14444_stored#14459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14458_stored#14460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#14454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14452_stored#14453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14442_in_dense#14446 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#14462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#14463 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#14464 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#14452_stored#14453, ##G_T#14458_stored#14460, ##active#14442_alt#14444, ##active#14442_in_dense#14446, #G_T#14452, #G_stored#14454, #active#14442, #push_pull_condition#14464, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1f73dedd37264198b0e1abc8dba9f0f1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v15 .= 0.0
        v15[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v14[] <= v15[])
        return v5,v2,v6,v7,v0,v4,v8,v16,v9,v10,v3,v11,v12,v13
    end
end)

# block kernel 18
# arguments: ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#14452 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#14452_stored#14453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14458_stored#14460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14442_in_dense#14446 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#14454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#15106 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#14452_stored#14453, ##G_T#14458_stored#14460, ##active#14442_alt#14444, ##active#14442_in_dense#14446, #G_T#14452, #G_stored#14454, #active#14442, D, D_new, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.ShortCircuitScalar{Inf, Float64}()
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_12b28b5a284e487387bb8fb658c74d60(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= Inf
        for v25 = 1:v16
            v14 .= Inf
            for v26 = 1:v15
                v14[] <<min>>= (v0[Finch.follow(v26)] + v1[v26,v25])
            end
            v13[v25] <<min>>= v14[]
        end
        return v2,v3,v0,v4,v1,v5,v6,v7,v13,v8,v9,v10,v11,v12
    end
end)

# block kernel 19
# arguments: ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#14452_stored#14453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14458_stored#14460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14442_in_dense#14446 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#14452 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#14454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#14452_stored#14453, ##G_T#14458_stored#14460, ##active#14442_alt#14444, ##active#14442_in_dense#14446, #G_T#14452, #G_stored#14454, #active#14442, D, D_new, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_55e692070013425a86f35c9e15cf6c0f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= Inf
        for v24 = 1:v14
            if !isequal(v0[v24],Inf)
                for v25 = 1:v16
                    v13[v25] <<min>>= (v0[v24] + v1[v25,v24])
                end
            end
        end
        return v2,v3,v0,v4,v5,v6,v7,v8,v13,v9,v1,v10,v11,v12
    end
end)

# block kernel 20
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#14452_stored#14453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#14458_stored#14460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#14442_alt#14444 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#14442_in_dense#14446 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#14452 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#14454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#14442 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#14439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#14452_stored#14453, ##G_T#14458_stored#14460, ##active#14442_alt#14444, ##active#14442_in_dense#14446, #G_T#14452, #G_stored#14454, #active#14442, #condition#14439, D, D_prev, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_d97e6d94af7d43e4a3e6ae7859d6e2b9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v26 = 1:v17
            v0[v26] <<min>>= v1[v26]
        end
        v14 .= false
        for v27 = 1:v16
            v14[] |= !isequal(v0[v27],v2[v27])
        end
        v3[] += 1
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= Finch.and(v14[],(v3[] < finch_size(v4,0)))
        return v5,v6,v7,v8,v9,v10,v11,v15,v0,v2,v4,v12,v14,v13,v3
    end
end)

# block kernel 21
# arguments: ##active#14442_in_dense#14446 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), source :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#14442_in_alt#14451 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#14442_in_alt#14451, D, G, P, changed, source
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f535157dc46b43788cb81412fdfd92d4(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= !(v0[])
        return v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 22
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1)))
# produces: D, P
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v2 = 1
    Finch.@finch_kernel function kernel_707f4040eea547f3ba78be13ae1dd406(v0,v1,v2)
        v0 .= Inf
        for v4 = 1:v2
            v0[v4] <<Finch.initwrite(Inf)>>= -1
        end
        return v0,v1
    end
end)

# block kernel 23
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#14441 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#14441, D, G, source
# reuses kernel_6a9c20a60b0e459fbd81f1a5ac0da04d

# block kernel 24
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), I :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), #P_argmin#15207 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=(np.float64(inf), np.int64(-1)))))
# produces: D, P
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel((Inf, -1), Tuple{Float64, Int64}[]), 1))
        v6 = 1
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_418732b1c2f9477da0ff1e7e91761b88(v0,v1,v2,v3,v4,v5,v6,v8,v12)
        v5 .= (Inf, -1)
        for v13 = 1:v6
            for v14 = 1:v8
                v5[v14] <<Finch.minby>>= ((v0[v13] + ifelse(v1[v14,v13],Inf,v2[v14,v13])), (v13 - 1))
            end
        end
        v4 .= -1
        for v15 = 1:v12
            v4[v15] <<Finch.initwrite(-1)>>= last(v5[v15])
        end
        v4[identity(v3[] + 1)] := -1
        return v0,v4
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
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel((Inf, -1), fill(Tuple{Float64, Int64}((Inf, -1)), d1)), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))

function bellman_ford(G, source)
    local _init_arg_14435, D, _init_arg_14436, P, t, changed, _condition_14439, D_prev, _init_arg_14443, _active_14442, D_new, _init_arg_14445, __active_14442_alt_14444, __active_14442_in_dense_14446, _G_T_14452, _G_stored_14454, __G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_nnz_14449, __active_14442_use_dense_14447, __active_14442_to_sparse_14448, __active_14442_stored_14450, _push_pull_cost_14455, _push_pull_cost_14456, _push_pull_condition_14457, _short_circuit_14980, ___active_14442_alt_14444_stored_14459, _push_pull_cost_14462, _push_pull_cost_14463, _push_pull_condition_14464, _short_circuit_15106, __active_14442_in_alt_14451, _init_arg_14441, I, _P_argmin_15207
    glam_args = (G, source, )
    _init_arg_14435 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_14435, G, source, ) = kernel_aa1b9db5a33a4cb192a0173c0247bd64(G, source, _init_arg_14435)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14435[]))), Int(_init_arg_14435[])))
    _init_arg_14435 = glam_release!(_init_arg_14435, glam_args)
    _init_arg_14436 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_14436, D, G, source, ) = kernel_6a9c20a60b0e459fbd81f1a5ac0da04d(G, D, source, _init_arg_14436)
    P = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), Int(_init_arg_14436[]))), Int(_init_arg_14436[])))
    _init_arg_14436 = glam_release!(_init_arg_14436, glam_args)
    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_14439 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_condition_14439, D, G, P, changed, source, t, ) = kernel_263c4d14d39e46c79e803e64db9ec96a(D, source, G, P, t, changed, _condition_14439)
    while _condition_14439[]
        _condition_14439 = glam_release!(_condition_14439, glam_args)
        D_prev = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_14443 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_14443, D, D_prev, G, P, source, t, ) = kernel_576973c7b0a146d492c2ce2837914971(D, G, P, source, t, D_prev, _init_arg_14443, finch_size(D, 0))
        changed = glam_release!(changed, glam_args)
        _active_14442 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14443[]))), Int(_init_arg_14443[])))
        _init_arg_14443 = glam_release!(_init_arg_14443, glam_args)
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_14439 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _init_arg_14445 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_condition_14439, _init_arg_14445, D, D_prev, G, P, changed, source, t, ) = kernel_7920801eef0940aa93d4e5860f9bfcbb(D, G, D_prev, t, _active_14442, P, source, D_new, changed, _condition_14439, _init_arg_14445, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        _active_14442 = glam_release!(_active_14442, glam_args)
        D_new = glam_release!(D_new, glam_args)
        __active_14442_alt_14444 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14445[]))), Int(_init_arg_14445[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14445[])), Finch.PlusOneVector(Int64[])))
        _init_arg_14445 = glam_release!(_init_arg_14445, glam_args)
        __active_14442_in_dense_14446 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_14442_alt_14444, __active_14442_in_dense_14446, _condition_14439, D, D_prev, G, P, changed, source, t, ) = kernel_b14521217e1c4a759b4aedcc528a526e(__active_14442_alt_14444, _condition_14439, D, D_prev, G, P, changed, source, t, __active_14442_in_dense_14446)
        while _condition_14439[]
            _condition_14439 = glam_release!(_condition_14439, glam_args)
            changed = glam_release!(changed, glam_args)
            _active_14442 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D_prev, 0), ))
            D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D_prev, 0), ))
            changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _condition_14439 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_14442_alt_14444, __active_14442_in_dense_14446, _active_14442, _condition_14439, D, D_prev, G, P, changed, source, t, ) = kernel_3feded2e298b4ffc923c4bbc7ae23a75(D_prev, D, G, t, __active_14442_alt_14444, __active_14442_in_dense_14446, P, source, _active_14442, D_new, changed, _condition_14439, finch_size(D_prev, 0), finch_size(D, 0), finch_size(G, 1), finch_size(_active_14442, 0), finch_size(D_new, 0))
            D_new = glam_release!(D_new, glam_args)
            _G_T_14452 = glam_transpose(G, (1, 0,))
            _G_stored_14454 = glam_dimension_size(G, 1)
            __G_T_14452_stored_14453 = glam_dimension_size(_G_T_14452, 1)
            __G_T_14458_stored_14460 = glam_dimension_size(_G_T_14452, 1)
            while _condition_14439[]
                _condition_14439 = glam_release!(_condition_14439, glam_args)
                changed = glam_release!(changed, glam_args)
                if __active_14442_in_dense_14446[]
                    __active_14442_in_dense_14446 = glam_release!(__active_14442_in_dense_14446, glam_args)
                    _active_14442 = glam_release!(_active_14442, glam_args)
                    _active_14442 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D_prev, 0), ))
                    __active_14442_nnz_14449 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_14442_use_dense_14447 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_14442_to_sparse_14448 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_to_sparse_14448, __active_14442_use_dense_14447, _G_T_14452, _G_stored_14454, _active_14442, D, D_prev, G, P, source, t, ) = kernel_8392c24e19e94d1eb3ce0fc47e066272(D_prev, D, __G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, _G_T_14452, _G_stored_14454, G, P, source, t, _active_14442, __active_14442_nnz_14449, __active_14442_use_dense_14447, __active_14442_to_sparse_14448, finch_size(D_prev, 0), finch_size(_active_14442, 0))
                    __active_14442_nnz_14449 = glam_release!(__active_14442_nnz_14449, glam_args)
                    if __active_14442_to_sparse_14448[]
                        __active_14442_to_sparse_14448 = glam_release!(__active_14442_to_sparse_14448, glam_args)
                        __active_14442_alt_14444 = glam_release!(__active_14442_alt_14444, glam_args)
                        __active_14442_alt_14444 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_active_14442, 0), ))
                        (__G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_use_dense_14447, _G_T_14452, _G_stored_14454, _active_14442, D, D_prev, G, P, source, t, ) = kernel_b489d7ea1d5b4a1783ba7bcf800fd425(_active_14442, __G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_use_dense_14447, _G_T_14452, _G_stored_14454, D, D_prev, G, P, source, t, __active_14442_alt_14444, finch_size(_active_14442, 0))
                    else
                        __active_14442_to_sparse_14448 = glam_release!(__active_14442_to_sparse_14448, glam_args)
                    end
                else
                    __active_14442_in_dense_14446 = glam_release!(__active_14442_in_dense_14446, glam_args)
                    __active_14442_alt_14444 = glam_release!(__active_14442_alt_14444, glam_args)
                    __active_14442_alt_14444 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(D_prev, 0), ))
                    (__G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, _G_T_14452, _G_stored_14454, _active_14442, D, D_prev, G, P, source, t, ) = kernel_29e82227814e48468c594ee9a49b4cd1(D_prev, D, __G_T_14452_stored_14453, __G_T_14458_stored_14460, _G_T_14452, _G_stored_14454, _active_14442, G, P, source, t, __active_14442_alt_14444, finch_size(D_prev, 0))
                    __active_14442_stored_14450 = glam_dimension_size(__active_14442_alt_14444, 0)
                    __active_14442_use_dense_14447 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_use_dense_14447, _G_T_14452, _G_stored_14454, _active_14442, D, D_prev, G, P, source, t, ) = kernel_82ce8e98878c484ca6c7dbba9a8aaf2c(__active_14442_stored_14450, __active_14442_alt_14444, __G_T_14452_stored_14453, __G_T_14458_stored_14460, _G_T_14452, _G_stored_14454, _active_14442, D, D_prev, G, P, source, t, __active_14442_use_dense_14447)
                    __active_14442_stored_14450 = glam_release!(__active_14442_stored_14450, glam_args)
                    if __active_14442_use_dense_14447[]
                        _active_14442 = glam_release!(_active_14442, glam_args)
                        _active_14442 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__active_14442_alt_14444, 0), ))
                        (__G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_use_dense_14447, _G_T_14452, _G_stored_14454, _active_14442, D, D_prev, G, P, source, t, ) = kernel_8258027baecf44cdb989a378249d7c1d(__active_14442_alt_14444, __G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_use_dense_14447, _G_T_14452, _G_stored_14454, D, D_prev, G, P, source, t, _active_14442, finch_size(__active_14442_alt_14444, 0))
                    end
                end
                __active_14442_in_dense_14446 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_in_dense_14446, __active_14442_use_dense_14447, _G_T_14452, _G_stored_14454, _active_14442, D, D_prev, G, P, source, t, ) = kernel_32f0939dec1a45118585db0d5b2c50ca(__active_14442_use_dense_14447, __G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, _G_T_14452, _G_stored_14454, _active_14442, D, D_prev, G, P, source, t, __active_14442_in_dense_14446)
                if __active_14442_use_dense_14447[]
                    __active_14442_use_dense_14447 = glam_release!(__active_14442_use_dense_14447, glam_args)
                    _push_pull_cost_14455 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_14456 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_condition_14457 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_in_dense_14446, _G_T_14452, _G_stored_14454, _active_14442, _push_pull_condition_14457, D, D_prev, G, P, source, t, ) = kernel_f1b0756c1b454439ba2fb4a3dd70e1f0(_active_14442, D, D_prev, _G_T_14452, __G_T_14452_stored_14453, G, _G_stored_14454, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_in_dense_14446, P, source, t, _push_pull_cost_14455, _push_pull_cost_14456, _push_pull_condition_14457, finch_size(_active_14442, 0))
                    _push_pull_cost_14455 = glam_release!(_push_pull_cost_14455, glam_args)
                    _push_pull_cost_14456 = glam_release!(_push_pull_cost_14456, glam_args)
                    if _push_pull_condition_14457[]
                        _push_pull_condition_14457 = glam_release!(_push_pull_condition_14457, glam_args)
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_14452, 0), ))
                        _short_circuit_14980 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_in_dense_14446, _G_T_14452, _G_stored_14454, _active_14442, D, D_new, D_prev, G, P, source, t, ) = kernel_d689b26fac3443c2bbb4231ffa3f3893(_active_14442, _G_T_14452, __G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_in_dense_14446, _G_stored_14454, D, D_prev, G, P, source, t, D_new, _short_circuit_14980, finch_size(_active_14442, 0), finch_size(_G_T_14452, 0))
                        _short_circuit_14980 = glam_release!(_short_circuit_14980, glam_args)
                    else
                        _push_pull_condition_14457 = glam_release!(_push_pull_condition_14457, glam_args)
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (__G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_in_dense_14446, _G_T_14452, _G_stored_14454, _active_14442, D, D_new, D_prev, G, P, source, t, ) = kernel_c096eb84600447e3ad55887c33910f2e(_active_14442, G, __G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_in_dense_14446, _G_T_14452, _G_stored_14454, D, D_prev, P, source, t, D_new, finch_size(_active_14442, 0), finch_size(G, 1))
                    end
                else
                    __active_14442_use_dense_14447 = glam_release!(__active_14442_use_dense_14447, glam_args)
                    (__G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_in_dense_14446, _G_T_14452, _G_stored_14454, _active_14442, D, D_prev, G, P, source, t, ) = kernel_3206d41ba35f4aa98a06fedaa885798c(__active_14442_alt_14444, D, D_prev, __G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_in_dense_14446, _G_T_14452, _G_stored_14454, _active_14442, G, P, source, t, finch_size(__active_14442_alt_14444, 0))
                    ___active_14442_alt_14444_stored_14459 = glam_dimension_size(__active_14442_alt_14444, 0)
                    _push_pull_cost_14462 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_14463 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_condition_14464 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_in_dense_14446, _G_T_14452, _G_stored_14454, _active_14442, _push_pull_condition_14464, D, D_prev, G, P, source, t, ) = kernel_1f73dedd37264198b0e1abc8dba9f0f1(_G_T_14452, ___active_14442_alt_14444_stored_14459, __G_T_14458_stored_14460, G, _G_stored_14454, __G_T_14452_stored_14453, __active_14442_alt_14444, __active_14442_in_dense_14446, _active_14442, D, D_prev, P, source, t, _push_pull_cost_14462, _push_pull_cost_14463, _push_pull_condition_14464)
                    ___active_14442_alt_14444_stored_14459 = glam_release!(___active_14442_alt_14444_stored_14459, glam_args)
                    _push_pull_cost_14462 = glam_release!(_push_pull_cost_14462, glam_args)
                    _push_pull_cost_14463 = glam_release!(_push_pull_cost_14463, glam_args)
                    if _push_pull_condition_14464[]
                        _push_pull_condition_14464 = glam_release!(_push_pull_condition_14464, glam_args)
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_14452, 0), ))
                        _short_circuit_15106 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_in_dense_14446, _G_T_14452, _G_stored_14454, _active_14442, D, D_new, D_prev, G, P, source, t, ) = kernel_12b28b5a284e487387bb8fb658c74d60(__active_14442_alt_14444, _G_T_14452, __G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_in_dense_14446, _G_stored_14454, _active_14442, D, D_prev, G, P, source, t, D_new, _short_circuit_15106, finch_size(__active_14442_alt_14444, 0), finch_size(_G_T_14452, 0))
                        _short_circuit_15106 = glam_release!(_short_circuit_15106, glam_args)
                    else
                        _push_pull_condition_14464 = glam_release!(_push_pull_condition_14464, glam_args)
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (__G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_in_dense_14446, _G_T_14452, _G_stored_14454, _active_14442, D, D_new, D_prev, G, P, source, t, ) = kernel_55e692070013425a86f35c9e15cf6c0f(__active_14442_alt_14444, G, __G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_in_dense_14446, _G_T_14452, _G_stored_14454, _active_14442, D, D_prev, P, source, t, D_new, finch_size(__active_14442_alt_14444, 0), finch_size(G, 1))
                    end
                end
                changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _condition_14439 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_in_dense_14446, _G_T_14452, _G_stored_14454, _active_14442, _condition_14439, D, D_prev, G, P, changed, source, t, ) = kernel_d97e6d94af7d43e4a3e6ae7859d6e2b9(D, D_new, D_prev, t, G, __G_T_14452_stored_14453, __G_T_14458_stored_14460, __active_14442_alt_14444, __active_14442_in_dense_14446, _G_T_14452, _G_stored_14454, _active_14442, P, source, changed, _condition_14439, finch_size(D, 0), finch_size(D_new, 0))
                D_new = glam_release!(D_new, glam_args)
            end
            _condition_14439 = glam_release!(_condition_14439, glam_args)
            break
        end
        _condition_14439 = glam_release!(_condition_14439, glam_args)
        __active_14442_in_alt_14451 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_14442_in_alt_14451, D, G, P, changed, source, ) = kernel_f535157dc46b43788cb81412fdfd92d4(__active_14442_in_dense_14446, D, G, P, changed, source, __active_14442_in_alt_14451)
        __active_14442_alt_14444 = glam_release!(__active_14442_alt_14444, glam_args)
        __active_14442_in_dense_14446 = glam_release!(__active_14442_in_dense_14446, glam_args)
        _active_14442 = glam_release!(_active_14442, glam_args)
        D_prev = glam_release!(D_prev, glam_args)
        t = glam_release!(t, glam_args)
        if __active_14442_in_alt_14451[]
            __active_14442_in_alt_14451 = glam_release!(__active_14442_in_alt_14451, glam_args)
        else
            __active_14442_in_alt_14451 = glam_release!(__active_14442_in_alt_14451, glam_args)
        end
        break
    end
    _condition_14439 = glam_release!(_condition_14439, glam_args)
    t = glam_release!(t, glam_args)
    if changed[]
        changed = glam_release!(changed, glam_args)
        (D, P, ) = kernel_707f4040eea547f3ba78be13ae1dd406(D, P, finch_size(D, 0))
        return (D, P, )
    else
        changed = glam_release!(changed, glam_args)
        P = glam_release!(P, glam_args)
    end
    _init_arg_14441 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_14441, D, G, source, ) = kernel_6a9c20a60b0e459fbd81f1a5ac0da04d(G, D, source, _init_arg_14441)
    I = glam_diagonal(_init_arg_14441)
    _init_arg_14441 = glam_release!(_init_arg_14441, glam_args)
    P = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(I, 1), ))
    _P_argmin_15207 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(I, 1), ))
    (D, P, ) = kernel_418732b1c2f9477da0ff1e7e91761b88(D, I, G, source, P, _P_argmin_15207, finch_size(D, 0), finch_size(I, 1), finch_size(_P_argmin_15207, 0))
    _P_argmin_15207 = glam_release!(_P_argmin_15207, glam_args)
    I = glam_release!(I, glam_args)
    return (D, P, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = bellman_ford(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
