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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#0, G, source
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#1 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#1, D, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_61f9c9a30cba43cd8e025bfd5d47a790(v0,v1,v2,v3)
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v3,v1,v0,v2
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), t :: FiberTensorFType(ElementLevelFType(fv=0)), changed :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: D, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_92fe409cfbb54e5aaa96644ed04961f9(v0,v1,v2,v3,v4,v5)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= 0
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v2,v3,v5,v1,v4
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), t :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #D_prev#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#4 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_prev#6, #condition#4, D, D_new, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v11 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_cf67706fd9454d679e52723a9a5643d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v11,v14)
        v5 .= Inf
        for v15 = 1:v9
            v5[v15] <<Finch.initwrite(Inf)>>= v0[v15]
        end
        v6 .= Inf
        for v16 = 1:v9
            if !isequal(v0[v16],Inf)
                for v17 = 1:v11
                    v6[v17] <<min>>= (v0[v16] + v1[v17,v16])
                end
            end
        end
        v7 .= false
        for v18 = 1:v14
            v7[] |= (v6[v18] < v0[v18])
        end
        for v19 = 1:v14
            v0[v19] <<min>>= v6[v19]
        end
        v2[] += 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v2[] > finch_size(v1,0))
        return v5,v8,v0,v6,v1,v3,v7,v4,v2
    end
end)

# block kernel 4
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1)))
# produces: D, P
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v2 = 1
    Finch.@finch_kernel function kernel_9311edd0cd4a49fd8d679e553119c1a8(v0,v1,v2)
        v0 .= Inf
        for v4 = 1:v2
            v0[v4] <<Finch.initwrite(Inf)>>= -1
        end
        return v0,v1
    end
end)

# block kernel 5
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #G_T#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#13_staged#105 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#6, #G_T#13, D, D_new, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_ab943096047b4a3cb1f0a843e18908bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v18,v19)
        v9 .= Inf
        for v20 = 1:v10
            for v21 = 1:v11
                if !isequal(v0[v21,v20],Inf)
                    v9[v20,v21] <<Finch.initwrite(Inf)>>= v0[v21,v20]
                end
            end
        end
        v8 .= Inf
        for v22 = 1:v18
            for v23 = 1:v19
                if !isequal(v9[v23,v22],Inf)
                    v8[v23,v22] <<Finch.initwrite(Inf)>>= v9[v23,v22]
                end
            end
        end
        return v1,v8,v2,v3,v0,v4,v5,v6,v7
    end
end)

# block kernel 6
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #G_nonfill#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: #D_prev#6, #G_T#13, #G_nonfill#10, #G_stored#16, D, D_new, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_8a7eeaf16e254ca3868bb29ac74113e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        for v21 = 1:v11
            for v22 = 1:v12
                if !isequal(!isequal(v0[v22,v21],Inf),false)
                    v10[v22,v21] <<Finch.initwrite(false)>>= !isequal(v0[v22,v21],Inf)
                end
            end
        end
        return v1,v2,v10,v3,v4,v5,v0,v6,v7,v8,v9
    end
end)

# block kernel 7
# arguments: #D_prev#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#13_stored#15 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #active#7 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#11 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#13_stored#15, #D_prev#6, #G_T#13, #G_nonfill#10, #G_stored#16, #active_result#11, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
        v16 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_6d8674d169824b6992d07c146f46fe6c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v16,v23)
        v11 .= false
        for v25 = 1:v13
            if !isequal(!isequal(v0[v25],v1[v25]),false)
                v11[v25] <<Finch.initwrite(false)>>= !isequal(v0[v25],v1[v25])
            end
        end
        for v26 = 1:v23
            if v11[v26]
                v0[v26] := v1[v26]
            end
        end
        v12 .= false
        for v27 = 1:v23
            if !isequal(v11[v27],false)
                for v28 = 1:v16
                    if !isequal(Finch.and(v11[v27],v2[v28,v27]),false)
                        v12[v28] |= Finch.and(v11[v27],v2[v28,v27])
                    end
                end
            end
        end
        return v3,v0,v4,v2,v5,v12,v1,v6,v7,v8,v9,v10
    end
end)

# block kernel 8
# arguments: ##active_result#11_stored#14 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#13_stored#15 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#16 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#11 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#17 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#18 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#19 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#13_stored#15, #D_prev#6, #G_T#13, #G_nonfill#10, #G_stored#16, #active_result#11, #push_pull_condition#19, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_68ce83068ba44365ac520f193c98ce29(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(finch_size(v2,0),v3[]),1))
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v2,0),finch_size(v4,0)),1) * max(min(v0[],v5[]),1))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v13[] <= v14[])
        return v3,v6,v1,v7,v5,v8,v15,v2,v9,v4,v10,v11,v12
    end
end)

# block kernel 9
# arguments: #active_result#11 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#13_stored#15 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_nonfill#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#16 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_new#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#259 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##G_T#13_stored#15, #D_new_new#8, #D_prev#6, #G_T#13, #G_nonfill#10, #G_stored#16, #active_result#11, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.ShortCircuitScalar{Inf, Float64}()
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_2afab1ad21aa430ab2fcd4c1721beaaf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= Inf
        for v26 = 1:v14
            if !isequal(v0[v26],false)
                v13 .= Inf
                for v27 = 1:v15
                    v13[] <<min>>= (ifelse(v0[v26],0,Inf) + v1[v27] + v2[v27,v26])
                end
                v12[v26] <<min>>= v13[]
            end
        end
        return v3,v12,v4,v2,v5,v6,v0,v1,v7,v8,v9,v10,v11
    end
end)

# block kernel 10
# arguments: #active_result#11 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#13_stored#15 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#16 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), t :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_new#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##G_T#13_stored#15, #D_new_new#8, #D_prev#6, #G_T#13, #G_nonfill#10, #G_stored#16, #active_result#11, D, D_new, G, P, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_89e2c959b8a34faa877706879cd7875f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v25 = 1:v14
            if !isequal(v1[v25],Inf)
                for v26 = 1:v13
                    v12[v26] <<min>>= (ifelse(v0[Finch.follow(v26)],0,Inf) + v1[v25] + v2[v26,v25])
                end
            end
        end
        return v3,v12,v4,v5,v6,v7,v0,v1,v8,v2,v9,v10,v11
    end
end)

# block kernel 11
# arguments: #active_result#11 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_new_new#8 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), t :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#13_stored#15 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#6 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#13 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_nonfill#10 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#16 :: FiberTensorFType(ElementLevelFType(fv=0.0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_merged#9 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), changed :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#4 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#13_stored#15, #D_prev#6, #G_T#13, #G_nonfill#10, #G_stored#16, #condition#4, D, D_new, G, P, changed, source, t
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, Int64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_63b82e653bb84320b5c3cb46b947c0b9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v28)
        v13 .= Inf
        for v29 = 1:v16
            v13[v29] <<Finch.initwrite(Inf)>>= ifelse(v0[v29],v1[v29],v2[v29])
        end
        v14 .= false
        for v30 = 1:v28
            v14[] |= (v13[v30] < v3[v30])
        end
        for v31 = 1:v28
            v3[v31] <<min>>= v13[v31]
        end
        v4[] += 1
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v4[] > finch_size(v5,0))
        return v6,v7,v8,v9,v10,v15,v3,v13,v5,v11,v14,v12,v4
    end
end)

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1)))
# produces: D, P
# reuses kernel_9311edd0cd4a49fd8d679e553119c1a8

# block kernel 13
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#5 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#5, D, G, source
# reuses kernel_61f9c9a30cba43cd8e025bfd5d47a790

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), I :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), P :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=-1))), #P_argmin#397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=(np.float64(inf), np.int64(-1)))))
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
    Finch.@finch_kernel function kernel_d50be2a9a82d4c8a83d840786895d7a8(v0,v1,v2,v3,v4,v5,v6,v8,v12)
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
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1, 1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8()))
glam_alloc_9(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), d1)), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1)))
glam_alloc_10(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel((Inf, -1), fill(Tuple{Float64, Int64}((Inf, -1)), d1)), d1))
const GLAM_POOL_10 = glam_pool(typeof(glam_alloc_10(1)))

function bellman_ford(G, source)
    local _init_arg_0, D, _init_arg_1, P, t, changed, _D_prev_6, D_new, _condition_4, __G_T_13_found_20, _G_T_13, __G_T_13_staged_105, _G_stored_16, _G_nonfill_10, __G_T_13_stored_15, _active_7, _active_result_11, __active_result_11_stored_14, _push_pull_cost_17, _push_pull_cost_18, _push_pull_condition_19, _D_new_new_8, _short_circuit_259, _D_new_merged_9, _init_arg_5, I, _P_argmin_397
    glam_args = (G, source, )
    _init_arg_0 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_0, G, source, ) = kernel_acb4104591594d7086d3537177175e97(G, source, _init_arg_0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_0[]))), Int(_init_arg_0[])))
    _init_arg_0 = glam_release!(_init_arg_0, glam_args)
    _init_arg_1 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_1, D, G, source, ) = kernel_61f9c9a30cba43cd8e025bfd5d47a790(G, D, source, _init_arg_1)
    P = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(-1, fill(Int64(-1), Int(_init_arg_1[]))), Int(_init_arg_1[])))
    _init_arg_1 = glam_release!(_init_arg_1, glam_args)
    t = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (D, G, P, changed, source, t, ) = kernel_92fe409cfbb54e5aaa96644ed04961f9(D, source, G, P, t, changed)
    while changed[]
        changed = glam_release!(changed, glam_args)
        _D_prev_6 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_4 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_prev_6, _condition_4, D, D_new, G, P, changed, source, t, ) = kernel_cf67706fd9454d679e52723a9a5643d2(D, G, t, P, source, _D_prev_6, D_new, changed, _condition_4, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        if _condition_4[]
            _condition_4 = glam_release!(_condition_4, glam_args)
            (D, P, ) = kernel_9311edd0cd4a49fd8d679e553119c1a8(D, P, finch_size(D, 0))
            _D_prev_6 = glam_release!(_D_prev_6, glam_args)
            D_new = glam_release!(D_new, glam_args)
            changed = glam_release!(changed, glam_args)
            t = glam_release!(t, glam_args)
            return (D, P, )
        else
            _condition_4 = glam_release!(_condition_4, glam_args)
        end
        __G_T_13_found_20 = glam_has_transpose(G, (1, 0,))
        if __G_T_13_found_20[]
            __G_T_13_found_20 = glam_release!(__G_T_13_found_20, glam_args)
            _G_T_13 = glam_transpose(G, (1, 0,))
        else
            __G_T_13_found_20 = glam_release!(__G_T_13_found_20, glam_args)
            _G_T_13 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(G, 1), finch_size(G, 0), ))
            __G_T_13_staged_105 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), finch_size(G, 0), ))
            (_D_prev_6, _G_T_13, D, D_new, G, P, changed, source, t, ) = kernel_ab943096047b4a3cb1f0a843e18908bf(G, _D_prev_6, D, D_new, P, changed, source, t, _G_T_13, __G_T_13_staged_105, finch_size(G, 0), finch_size(G, 1), finch_size(__G_T_13_staged_105, 0), finch_size(__G_T_13_staged_105, 1))
            __G_T_13_staged_105 = glam_release!(__G_T_13_staged_105, glam_args)
        end
        _G_stored_16 = glam_dimension_size(G, 1)
        _G_nonfill_10 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 0), finch_size(G, 1), ))
        (_D_prev_6, _G_T_13, _G_nonfill_10, _G_stored_16, D, D_new, G, P, changed, source, t, ) = kernel_8a7eeaf16e254ca3868bb29ac74113e5(G, _D_prev_6, _G_T_13, _G_stored_16, D, D_new, P, changed, source, t, _G_nonfill_10, finch_size(G, 0), finch_size(G, 1))
        __G_T_13_stored_15 = glam_dimension_size(_G_T_13, 1)
        while changed[]
            changed = glam_release!(changed, glam_args)
            _active_7 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_6, 0), ))
            _active_result_11 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_nonfill_10, 1), ))
            (__G_T_13_stored_15, _D_prev_6, _G_T_13, _G_nonfill_10, _G_stored_16, _active_result_11, D, D_new, G, P, source, t, ) = kernel_6d8674d169824b6992d07c146f46fe6c(_D_prev_6, D, _G_nonfill_10, __G_T_13_stored_15, _G_T_13, _G_stored_16, D_new, G, P, source, t, _active_7, _active_result_11, finch_size(_D_prev_6, 0), finch_size(_G_nonfill_10, 1), finch_size(_active_7, 0))
            _active_7 = glam_release!(_active_7, glam_args)
            __active_result_11_stored_14 = glam_dimension_size(_active_result_11, 0)
            _push_pull_cost_17 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
            _push_pull_cost_18 = glam_acquire(glam_alloc_8, GLAM_POOL_8, ())
            _push_pull_condition_19 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_13_stored_15, _D_prev_6, _G_T_13, _G_nonfill_10, _G_stored_16, _active_result_11, _push_pull_condition_19, D, D_new, G, P, source, t, ) = kernel_68ce83068ba44365ac520f193c98ce29(__active_result_11_stored_14, _G_T_13, D, __G_T_13_stored_15, G, _G_stored_16, _D_prev_6, _G_nonfill_10, _active_result_11, D_new, P, source, t, _push_pull_cost_17, _push_pull_cost_18, _push_pull_condition_19)
            __active_result_11_stored_14 = glam_release!(__active_result_11_stored_14, glam_args)
            _push_pull_cost_17 = glam_release!(_push_pull_cost_17, glam_args)
            _push_pull_cost_18 = glam_release!(_push_pull_cost_18, glam_args)
            if _push_pull_condition_19[]
                _push_pull_condition_19 = glam_release!(_push_pull_condition_19, glam_args)
                _D_new_new_8 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_11, 0), ))
                _short_circuit_259 = Finch.ShortCircuitScalar{Inf, Float64}()
                (__G_T_13_stored_15, _D_new_new_8, _D_prev_6, _G_T_13, _G_nonfill_10, _G_stored_16, _active_result_11, D, D_new, G, P, source, t, ) = kernel_2afab1ad21aa430ab2fcd4c1721beaaf(_active_result_11, D, _G_T_13, __G_T_13_stored_15, _D_prev_6, _G_nonfill_10, _G_stored_16, D_new, G, P, source, t, _D_new_new_8, _short_circuit_259, finch_size(_active_result_11, 0), finch_size(D, 0))
                _short_circuit_259 = glam_release!(_short_circuit_259, glam_args)
            else
                _push_pull_condition_19 = glam_release!(_push_pull_condition_19, glam_args)
                _D_new_new_8 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_11, 0), ))
                (__G_T_13_stored_15, _D_new_new_8, _D_prev_6, _G_T_13, _G_nonfill_10, _G_stored_16, _active_result_11, D, D_new, G, P, source, t, ) = kernel_89e2c959b8a34faa877706879cd7875f(_active_result_11, D, G, __G_T_13_stored_15, _D_prev_6, _G_T_13, _G_nonfill_10, _G_stored_16, D_new, P, source, t, _D_new_new_8, finch_size(_active_result_11, 0), finch_size(D, 0))
            end
            _D_new_merged_9 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_result_11, 0), ))
            changed = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _condition_4 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            glam_release!(D_new, glam_args)
            (__G_T_13_stored_15, _D_prev_6, _G_T_13, _G_nonfill_10, _G_stored_16, _condition_4, D, D_new, G, P, changed, source, t, ) = kernel_63b82e653bb84320b5c3cb46b947c0b9(_active_result_11, _D_new_new_8, D_new, D, t, G, __G_T_13_stored_15, _D_prev_6, _G_T_13, _G_nonfill_10, _G_stored_16, P, source, _D_new_merged_9, changed, _condition_4, finch_size(_active_result_11, 0), finch_size(_D_new_merged_9, 0))
            _D_new_new_8 = glam_release!(_D_new_new_8, glam_args)
            _active_result_11 = glam_release!(_active_result_11, glam_args)
            if _condition_4[]
                _condition_4 = glam_release!(_condition_4, glam_args)
                (D, P, ) = kernel_9311edd0cd4a49fd8d679e553119c1a8(D, P, finch_size(D, 0))
                __G_T_13_stored_15 = glam_release!(__G_T_13_stored_15, glam_args)
                _D_prev_6 = glam_release!(_D_prev_6, glam_args)
                _G_T_13 = glam_release!(_G_T_13, glam_args)
                _G_nonfill_10 = glam_release!(_G_nonfill_10, glam_args)
                _G_stored_16 = glam_release!(_G_stored_16, glam_args)
                D_new = glam_release!(D_new, glam_args)
                changed = glam_release!(changed, glam_args)
                t = glam_release!(t, glam_args)
                return (D, P, )
            else
                _condition_4 = glam_release!(_condition_4, glam_args)
            end
        end
        changed = glam_release!(changed, glam_args)
        break
    end
    changed = glam_release!(changed, glam_args)
    _init_arg_5 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_5, D, G, source, ) = kernel_61f9c9a30cba43cd8e025bfd5d47a790(G, D, source, _init_arg_5)
    P = glam_release!(P, glam_args)
    t = glam_release!(t, glam_args)
    I = glam_diagonal(_init_arg_5)
    _init_arg_5 = glam_release!(_init_arg_5, glam_args)
    P = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(I, 1), ))
    _P_argmin_397 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(I, 1), ))
    (D, P, ) = kernel_d50be2a9a82d4c8a83d840786895d7a8(D, I, G, source, P, _P_argmin_397, finch_size(D, 0), finch_size(I, 1), finch_size(_P_argmin_397, 0))
    _P_argmin_397 = glam_release!(_P_argmin_397, glam_args)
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
