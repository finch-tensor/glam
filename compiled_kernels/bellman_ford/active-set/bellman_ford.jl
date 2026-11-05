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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#13948 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#13948, G, source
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#13949 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#13949, D, G, source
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#13952 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#13952, D, G, P, changed, source, t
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13956 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#13956, D, D_prev, G, P, source, t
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active#13955 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#13952 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#13958 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#13952, #init_arg#13958, D, D_prev, G, P, changed, source, t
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
# arguments: ##active#13955_alt#13957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #condition#13952 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13955_in_dense#13959 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13955_alt#13957, ##active#13955_in_dense#13959, #condition#13952, D, D_prev, G, P, changed, source, t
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
# arguments: D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13955_alt#13957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13955_in_dense#13959 :: FiberTensorFType(ElementLevelFType(fv=False)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #active#13955 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#13952 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13955_alt#13957, ##active#13955_in_dense#13959, #active#13955, #condition#13952, D, D_prev, G, P, changed, source, t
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
# arguments: D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13955_alt#13957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active#13955 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13955_nnz#13962 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13955_use_dense#13960 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13955_to_sparse#13961 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13955_alt#13957, ##active#13955_to_sparse#13961, ##active#13955_use_dense#13960, #active#13955, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_59a96dfa03c6469b8bebf3c5a2ef28f1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v17)
        v7 .= Inf
        for v18 = 1:v11
            v7[v18] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v18],v1[v18]),v1[v18],Inf)
        end
        v8 .= 0
        for v19 = 1:v17
            v8[] += !isequal(v7[v19],Inf)
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > (0.1 * finch_size(v7,0)))
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v9[])
        return v2,v10,v9,v7,v1,v0,v3,v4,v5,v6
    end
end)

# block kernel 8
# arguments: #active#13955 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13955_use_dense#13960 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13955_alt#13957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13955_alt#13957, ##active#13955_use_dense#13960, #active#13955, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = 1
    Finch.@finch_kernel function kernel_d7b775629c4c46979dea9a7eee2fe28d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8 .= Inf
        for v16 = 1:v9
            if !isequal(v0[v16],Inf)
                v8[v16] <<Finch.initwrite(Inf)>>= v0[v16]
            end
        end
        return v8,v1,v0,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 9
# arguments: D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13955 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13955_alt#13957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13955_alt#13957, #active#13955, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = 1
    Finch.@finch_kernel function kernel_ad75b8b29d6b406e8be0de64e6158fc1(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= Inf
        for v15 = 1:v8
            if !isequal(ifelse(!isequal(v0[v15],v1[v15]),v1[v15],Inf),Inf)
                v7[v15] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v15],v1[v15]),v1[v15],Inf)
            end
        end
        return v7,v2,v1,v0,v3,v4,v5,v6
    end
end)

# block kernel 10
# arguments: ##active#13955_stored#13963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13955_alt#13957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13955 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13955_use_dense#13960 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13955_alt#13957, ##active#13955_use_dense#13960, #active#13955, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cfe9f5232953475590d9457cec69f7c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v9,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 11
# arguments: ##active#13955_alt#13957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13955_use_dense#13960 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active#13955 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13955_alt#13957, ##active#13955_use_dense#13960, #active#13955, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = 1
    Finch.@finch_kernel function kernel_6462d7ffcb004584b0da7f2614db76ec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8 .= Inf
        for v16 = 1:v9
            v8[v16] <<Finch.initwrite(Inf)>>= v0[v16]
        end
        return v0,v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 12
# arguments: ##active#13955_use_dense#13960 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13955_alt#13957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13955 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13955_in_dense#13959 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13955_alt#13957, ##active#13955_in_dense#13959, ##active#13955_use_dense#13960, #active#13955, D, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4e355585bbb7435c9b3f266461689daa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= v0[]
        return v1,v9,v0,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 13
# arguments: #active#13955 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13955_alt#13957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13955_in_dense#13959 :: FiberTensorFType(ElementLevelFType(fv=False)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13955_alt#13957, ##active#13955_in_dense#13959, #active#13955, D, D_new, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_f34817cdfe7144f9928fa7f781c7411a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v14)
        for v18 = 1:v10
            if !isequal(v0[v18],Inf)
                v2[v18] := v1[v18]
            end
        end
        v9 .= Inf
        for v19 = 1:v10
            if !isequal(v0[v19],Inf)
                for v20 = 1:v14
                    v9[v20] <<min>>= (v0[v19] + v3[v20,v19])
                end
            end
        end
        return v4,v5,v0,v1,v9,v2,v3,v6,v7,v8
    end
end)

# block kernel 14
# arguments: ##active#13955_alt#13957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13955_in_dense#13959 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#13955 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13955_alt#13957, ##active#13955_in_dense#13959, #active#13955, D, D_new, D_prev, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_9108440ca31943f8a45286d54686485d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v14)
        for v18 = 1:v10
            if !isequal(v0[v18],Inf)
                v2[v18] := v1[v18]
            end
        end
        v9 .= Inf
        for v19 = 1:v10
            if !isequal(v0[v19],Inf)
                for v20 = 1:v14
                    v9[v20] <<min>>= (v0[v19] + v3[v20,v19])
                end
            end
        end
        return v0,v4,v5,v1,v9,v2,v3,v6,v7,v8
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_prev :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13955_alt#13957 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13955_in_dense#13959 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#13955 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#13952 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13955_alt#13957, ##active#13955_in_dense#13959, #active#13955, #condition#13952, D, D_prev, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_4f992c2e09cd4e2d97f4de0aa66cc701(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v20 = 1:v13
            v0[v20] <<min>>= v1[v20]
        end
        v10 .= false
        for v21 = 1:v12
            v10[] |= !isequal(v0[v21],v2[v21])
        end
        v3[] += 1
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= Finch.and(v10[],(v3[] < finch_size(v4,0)))
        return v5,v6,v7,v11,v0,v2,v4,v8,v10,v9,v3
    end
end)

# block kernel 16
# arguments: ##active#13955_in_dense#13959 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), source :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13955_in_alt#13964 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13955_in_alt#13964, D, G, P, changed, source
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

# block kernel 17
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

# block kernel 18
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#13954 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#13954, D, G, source
# reuses kernel_6a9c20a60b0e459fbd81f1a5ac0da04d

# block kernel 19
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), I :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), #P_argmin#14412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=(np.float64(inf), np.int64(-1)))))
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
glam_alloc_5(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), d1)), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel((Inf, -1), fill(Tuple{Float64, Int64}((Inf, -1)), d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))

function bellman_ford(G, source)
    local _init_arg_13948, D, _init_arg_13949, P, t, changed, _condition_13952, D_prev, _init_arg_13956, _active_13955, D_new, _init_arg_13958, __active_13955_alt_13957, __active_13955_in_dense_13959, __active_13955_nnz_13962, __active_13955_use_dense_13960, __active_13955_to_sparse_13961, __active_13955_stored_13963, __active_13955_in_alt_13964, _init_arg_13954, I, _P_argmin_14412
    glam_args = (G, source, )
    _init_arg_13948 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_13948, G, source, ) = kernel_aa1b9db5a33a4cb192a0173c0247bd64(G, source, _init_arg_13948)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13948[]))), Int(_init_arg_13948[])))
    _init_arg_13948 = glam_release!(_init_arg_13948, glam_args)
    _init_arg_13949 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_13949, D, G, source, ) = kernel_6a9c20a60b0e459fbd81f1a5ac0da04d(G, D, source, _init_arg_13949)
    P = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), Int(_init_arg_13949[]))), Int(_init_arg_13949[])))
    _init_arg_13949 = glam_release!(_init_arg_13949, glam_args)
    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_13952 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_condition_13952, D, G, P, changed, source, t, ) = kernel_263c4d14d39e46c79e803e64db9ec96a(D, source, G, P, t, changed, _condition_13952)
    while _condition_13952[]
        _condition_13952 = glam_release!(_condition_13952, glam_args)
        D_prev = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_13956 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_init_arg_13956, D, D_prev, G, P, source, t, ) = kernel_576973c7b0a146d492c2ce2837914971(D, G, P, source, t, D_prev, _init_arg_13956, finch_size(D, 0))
        changed = glam_release!(changed, glam_args)
        _active_13955 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13956[]))), Int(_init_arg_13956[])))
        _init_arg_13956 = glam_release!(_init_arg_13956, glam_args)
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_13952 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _init_arg_13958 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_condition_13952, _init_arg_13958, D, D_prev, G, P, changed, source, t, ) = kernel_7920801eef0940aa93d4e5860f9bfcbb(D, G, D_prev, t, _active_13955, P, source, D_new, changed, _condition_13952, _init_arg_13958, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        _active_13955 = glam_release!(_active_13955, glam_args)
        D_new = glam_release!(D_new, glam_args)
        __active_13955_alt_13957 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13958[]))), Int(_init_arg_13958[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13958[])), Finch.PlusOneVector(Int64[])))
        _init_arg_13958 = glam_release!(_init_arg_13958, glam_args)
        __active_13955_in_dense_13959 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_13955_alt_13957, __active_13955_in_dense_13959, _condition_13952, D, D_prev, G, P, changed, source, t, ) = kernel_b14521217e1c4a759b4aedcc528a526e(__active_13955_alt_13957, _condition_13952, D, D_prev, G, P, changed, source, t, __active_13955_in_dense_13959)
        while _condition_13952[]
            _condition_13952 = glam_release!(_condition_13952, glam_args)
            changed = glam_release!(changed, glam_args)
            _active_13955 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D_prev, 0), ))
            D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D_prev, 0), ))
            changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _condition_13952 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_13955_alt_13957, __active_13955_in_dense_13959, _active_13955, _condition_13952, D, D_prev, G, P, changed, source, t, ) = kernel_3feded2e298b4ffc923c4bbc7ae23a75(D_prev, D, G, t, __active_13955_alt_13957, __active_13955_in_dense_13959, P, source, _active_13955, D_new, changed, _condition_13952, finch_size(D_prev, 0), finch_size(D, 0), finch_size(G, 1), finch_size(_active_13955, 0), finch_size(D_new, 0))
            D_new = glam_release!(D_new, glam_args)
            while _condition_13952[]
                _condition_13952 = glam_release!(_condition_13952, glam_args)
                changed = glam_release!(changed, glam_args)
                if __active_13955_in_dense_13959[]
                    __active_13955_in_dense_13959 = glam_release!(__active_13955_in_dense_13959, glam_args)
                    _active_13955 = glam_release!(_active_13955, glam_args)
                    _active_13955 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D_prev, 0), ))
                    __active_13955_nnz_13962 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_13955_use_dense_13960 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_13955_to_sparse_13961 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_13955_alt_13957, __active_13955_to_sparse_13961, __active_13955_use_dense_13960, _active_13955, D, D_prev, G, P, source, t, ) = kernel_59a96dfa03c6469b8bebf3c5a2ef28f1(D_prev, D, __active_13955_alt_13957, G, P, source, t, _active_13955, __active_13955_nnz_13962, __active_13955_use_dense_13960, __active_13955_to_sparse_13961, finch_size(D_prev, 0), finch_size(_active_13955, 0))
                    __active_13955_nnz_13962 = glam_release!(__active_13955_nnz_13962, glam_args)
                    if __active_13955_to_sparse_13961[]
                        __active_13955_to_sparse_13961 = glam_release!(__active_13955_to_sparse_13961, glam_args)
                        __active_13955_alt_13957 = glam_release!(__active_13955_alt_13957, glam_args)
                        __active_13955_alt_13957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_active_13955, 0), ))
                        (__active_13955_alt_13957, __active_13955_use_dense_13960, _active_13955, D, D_prev, G, P, source, t, ) = kernel_d7b775629c4c46979dea9a7eee2fe28d(_active_13955, __active_13955_use_dense_13960, D, D_prev, G, P, source, t, __active_13955_alt_13957, finch_size(_active_13955, 0))
                    else
                        __active_13955_to_sparse_13961 = glam_release!(__active_13955_to_sparse_13961, glam_args)
                    end
                else
                    __active_13955_in_dense_13959 = glam_release!(__active_13955_in_dense_13959, glam_args)
                    __active_13955_alt_13957 = glam_release!(__active_13955_alt_13957, glam_args)
                    __active_13955_alt_13957 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(D_prev, 0), ))
                    (__active_13955_alt_13957, _active_13955, D, D_prev, G, P, source, t, ) = kernel_ad75b8b29d6b406e8be0de64e6158fc1(D_prev, D, _active_13955, G, P, source, t, __active_13955_alt_13957, finch_size(D_prev, 0))
                    __active_13955_stored_13963 = glam_dimension_size(__active_13955_alt_13957, 0)
                    __active_13955_use_dense_13960 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_13955_alt_13957, __active_13955_use_dense_13960, _active_13955, D, D_prev, G, P, source, t, ) = kernel_cfe9f5232953475590d9457cec69f7c9(__active_13955_stored_13963, __active_13955_alt_13957, _active_13955, D, D_prev, G, P, source, t, __active_13955_use_dense_13960)
                    __active_13955_stored_13963 = glam_release!(__active_13955_stored_13963, glam_args)
                    if __active_13955_use_dense_13960[]
                        _active_13955 = glam_release!(_active_13955, glam_args)
                        _active_13955 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__active_13955_alt_13957, 0), ))
                        (__active_13955_alt_13957, __active_13955_use_dense_13960, _active_13955, D, D_prev, G, P, source, t, ) = kernel_6462d7ffcb004584b0da7f2614db76ec(__active_13955_alt_13957, __active_13955_use_dense_13960, D, D_prev, G, P, source, t, _active_13955, finch_size(__active_13955_alt_13957, 0))
                    end
                end
                __active_13955_in_dense_13959 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_13955_alt_13957, __active_13955_in_dense_13959, __active_13955_use_dense_13960, _active_13955, D, D_prev, G, P, source, t, ) = kernel_4e355585bbb7435c9b3f266461689daa(__active_13955_use_dense_13960, __active_13955_alt_13957, _active_13955, D, D_prev, G, P, source, t, __active_13955_in_dense_13959)
                if __active_13955_use_dense_13960[]
                    __active_13955_use_dense_13960 = glam_release!(__active_13955_use_dense_13960, glam_args)
                    D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                    (__active_13955_alt_13957, __active_13955_in_dense_13959, _active_13955, D, D_new, D_prev, G, P, source, t, ) = kernel_f34817cdfe7144f9928fa7f781c7411a(_active_13955, D, D_prev, G, __active_13955_alt_13957, __active_13955_in_dense_13959, P, source, t, D_new, finch_size(_active_13955, 0), finch_size(G, 1))
                else
                    __active_13955_use_dense_13960 = glam_release!(__active_13955_use_dense_13960, glam_args)
                    D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                    (__active_13955_alt_13957, __active_13955_in_dense_13959, _active_13955, D, D_new, D_prev, G, P, source, t, ) = kernel_9108440ca31943f8a45286d54686485d(__active_13955_alt_13957, D, D_prev, G, __active_13955_in_dense_13959, _active_13955, P, source, t, D_new, finch_size(__active_13955_alt_13957, 0), finch_size(G, 1))
                end
                changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _condition_13952 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_13955_alt_13957, __active_13955_in_dense_13959, _active_13955, _condition_13952, D, D_prev, G, P, changed, source, t, ) = kernel_4f992c2e09cd4e2d97f4de0aa66cc701(D, D_new, D_prev, t, G, __active_13955_alt_13957, __active_13955_in_dense_13959, _active_13955, P, source, changed, _condition_13952, finch_size(D, 0), finch_size(D_new, 0))
                D_new = glam_release!(D_new, glam_args)
            end
            _condition_13952 = glam_release!(_condition_13952, glam_args)
            break
        end
        _condition_13952 = glam_release!(_condition_13952, glam_args)
        __active_13955_in_alt_13964 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_13955_in_alt_13964, D, G, P, changed, source, ) = kernel_f535157dc46b43788cb81412fdfd92d4(__active_13955_in_dense_13959, D, G, P, changed, source, __active_13955_in_alt_13964)
        __active_13955_alt_13957 = glam_release!(__active_13955_alt_13957, glam_args)
        __active_13955_in_dense_13959 = glam_release!(__active_13955_in_dense_13959, glam_args)
        _active_13955 = glam_release!(_active_13955, glam_args)
        D_prev = glam_release!(D_prev, glam_args)
        t = glam_release!(t, glam_args)
        if __active_13955_in_alt_13964[]
            __active_13955_in_alt_13964 = glam_release!(__active_13955_in_alt_13964, glam_args)
        else
            __active_13955_in_alt_13964 = glam_release!(__active_13955_in_alt_13964, glam_args)
        end
        break
    end
    _condition_13952 = glam_release!(_condition_13952, glam_args)
    t = glam_release!(t, glam_args)
    if changed[]
        changed = glam_release!(changed, glam_args)
        (D, P, ) = kernel_707f4040eea547f3ba78be13ae1dd406(D, P, finch_size(D, 0))
        return (D, P, )
    else
        changed = glam_release!(changed, glam_args)
        P = glam_release!(P, glam_args)
    end
    _init_arg_13954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_13954, D, G, source, ) = kernel_6a9c20a60b0e459fbd81f1a5ac0da04d(G, D, source, _init_arg_13954)
    I = glam_diagonal(_init_arg_13954)
    _init_arg_13954 = glam_release!(_init_arg_13954, glam_args)
    P = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(I, 1), ))
    _P_argmin_14412 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(I, 1), ))
    (D, P, ) = kernel_418732b1c2f9477da0ff1e7e91761b88(D, I, G, source, P, _P_argmin_14412, finch_size(D, 0), finch_size(I, 1), finch_size(_P_argmin_14412, 0))
    _P_argmin_14412 = glam_release!(_P_argmin_14412, glam_args)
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
