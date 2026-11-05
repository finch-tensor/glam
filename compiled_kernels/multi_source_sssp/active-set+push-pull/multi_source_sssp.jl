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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#30938 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#30938, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_b595319389ff49349c8b82d2883d7433(v0,v1,v2,v3,v4,v5)
        v2 .= Inf
        for v10 = 1:v4
            for v11 = 1:v5
                v2[v11,v10] <<Finch.initwrite(Inf)>>= ifelse(v0[v11,v10],0.0,Inf)
            end
        end
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= true
        return v3,v2,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#30896 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30897 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#30894, #init_arg#30896, #init_arg#30897, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_a037e3e1c89142cab7da1717b64288a4(v0,v1,v2,v3,v4,v5,v6)
        v2 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v2[v12,v11] <<Finch.initwrite(Inf)>>= v0[v12,v11]
            end
        end
        v3 .= 0
        v3[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v2,v3,v4,v0,v1
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#30899 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30900 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#30894, #init_arg#30899, #init_arg#30900, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = 1
        v8 = 1
        v10 = 1
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_8ef59bd34f904dccb55527892bc69795(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10,v15,v16)
        v4 .= Inf
        for v17 = 1:v7
            for v18 = 1:v8
                if !isequal(v0[v18,v17],Inf)
                    for v19 = 1:v10
                        v4[v19,v17] <<min>>= (v0[v18,v17] + v1[v19,v18])
                    end
                end
            end
        end
        for v20 = 1:v15
            for v21 = 1:v16
                v0[v21,v20] <<min>>= v4[v21,v20]
            end
        end
        v5 .= 0
        v5[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v6 .= 0
        v6[] <<Finch.initwrite(0)>>= finch_size(v2,1)
        return v3,v5,v6,v0,v1
    end
end)

# block kernel 3
# arguments: ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_in_dense#30901 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#30929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30895_alt#30898, ##active#30895_in_dense#30901, #D_prev#30894, #changed#30929, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_db2ef5105bb44823a93caa1f1360c837(v0,v1,v2,v3,v4,v5)
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= true
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= true
        return v0,v4,v1,v5,v2,v3
    end
end)

# block kernel 4
# arguments: #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_in_dense#30901 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#30895_alt#30898, ##active#30895_in_dense#30901, #D_prev#30894, #active#30895, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
        v12 = 1
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_0232f7c0aa6f4b00ab5e1d374ca2fd40(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12,v15,v16,v17,v18)
        v5 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                v5[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v20,v19],v1[v20,v19]),v1[v20,v19],Inf)
            end
        end
        for v21 = 1:v15
            for v22 = 1:v16
                if !isequal(v5[v22,v21],Inf)
                    v0[v22,v21] := v1[v22,v21]
                end
            end
        end
        v6 .= Inf
        for v23 = 1:v15
            for v24 = 1:v16
                if !isequal(v5[v24,v23],Inf)
                    for v25 = 1:v12
                        v6[v25,v23] <<min>>= (v5[v24,v23] + v2[v25,v24])
                    end
                end
            end
        end
        for v26 = 1:v17
            for v27 = 1:v18
                v1[v27,v26] <<min>>= v6[v27,v26]
            end
        end
        return v3,v4,v0,v5,v1,v2
    end
end)

# block kernel 5
# arguments: ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_in_dense#30901 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#30920 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_in_dense#30901, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, #changed#30920, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_706f117c72ec4cad8f680a758ff8e824(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 6
# arguments: #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_in_dense#30901 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#30894_prev#30921, ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_in_dense#30901, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_d3ba01187b5d4c0d97d114af87b20cfc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                v10[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
            end
        end
        return v10,v1,v2,v3,v4,v0,v5,v6,v7,v8,v9
    end
end)

# block kernel 7
# arguments: #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_nnz#30904 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#30895_use_dense#30902 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#30895_to_sparse#30903 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#30894_prev#30921, ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_to_sparse#30903, ##active#30895_use_dense#30902, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = 1
        v14 = 1
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_2a47d6b3a73f42e8b2424d16a8944a98(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v25,v26)
        v9 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                v9[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v28,v27],v1[v28,v27]),v1[v28,v27],Inf)
            end
        end
        v10 .= 0
        for v29 = 1:v25
            for v30 = 1:v26
                v10[] += !isequal(v9[v30,v29],Inf)
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > (0.1 * (finch_size(v9,0) * finch_size(v9,1))))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v3,v4,v5,v12,v11,v0,v6,v7,v9,v1,v8
    end
end)

# block kernel 8
# arguments: #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_use_dense#30902 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#30894_prev#30921, ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_use_dense#30902, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_1ad202697a1d4c00a94da0872ef4a6cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                if !isequal(v0[v26,v25],Inf)
                    v10[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
                end
            end
        end
        return v1,v2,v3,v10,v4,v5,v6,v7,v0,v8,v9
    end
end)

# block kernel 9
# arguments: #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#30894_prev#30921, ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_6c287b7bda9942148ae118beea0a423f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                if !isequal(ifelse(!isequal(v0[v25,v24],v1[v25,v24]),v1[v25,v24],Inf),Inf)
                    v9[v25,v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v25,v24],v1[v25,v24]),v1[v25,v24],Inf)
                end
            end
        end
        return v2,v3,v4,v9,v0,v5,v6,v7,v1,v8
    end
end)

# block kernel 10
# arguments: ##active#30895_stored#30905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_use_dense#30902 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#30894_prev#30921, ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_use_dense#30902, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0dfc0b0512284b2ab6dc4902e866e6a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v1,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 11
# arguments: ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_use_dense#30902 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#30894_prev#30921, ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_use_dense#30902, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_9d907a05eeab4f35957fd1703c0df2b2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                v10[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v10,v8,v9
    end
end)

# block kernel 12
# arguments: ##active#30895_use_dense#30902 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_in_dense#30901 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#30894_prev#30921, ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_in_dense#30901, ##active#30895_use_dense#30902, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7d723874659045638663a4e7b4bd0027(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v11,v0,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 13
# arguments: #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_in_dense#30901 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#30910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30912 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#30894_prev#30921, ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_in_dense#30901, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, #push_pull_condition#30912, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_e1d8c39fb1684d3b8db3372554e6e412(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v28 = 1:v14
            for v29 = 1:v15
                if !isequal(v0[v29,v28],Inf)
                    v2[v29,v28] := v1[v29,v28]
                end
            end
        end
        v11 .= 0.0
        v11[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v3,0),1)) * max(min(finch_size(v0,1),v4[]),1))
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v5,0)),1)) * max(v6[],1))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v11[] <= v12[])
        return v7,v4,v8,v9,v10,v2,v3,v6,v0,v13,v1,v5
    end
end)

# block kernel 14
# arguments: #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_in_dense#30901 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#31506 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#30894_prev#30921, ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_in_dense#30901, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_28d72cf02e02460d813fbcfcaa6635aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= Inf
        for v29 = 1:v13
            for v30 = 1:v15
                v12 .= Inf
                for v31 = 1:v14
                    v12[] <<min>>= (v0[v31,v29] + v1[v31,v30])
                end
                v11[v30,v29] <<min>>= v12[]
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v0,v9,v11,v10
    end
end)

# block kernel 15
# arguments: #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_in_dense#30901 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#30894_prev#30921, ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_in_dense#30901, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_5c4973a9fee944ff80476dbbeb6a6702(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],Inf)
                    for v30 = 1:v15
                        v11[v30,v28] <<min>>= (v0[v29,v28] + v1[v30,v29])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v1
    end
end)

# block kernel 16
# arguments: ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_in_dense#30901 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#30894_prev#30921, ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_in_dense#30901, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_39ad92bf40ca46a3bafc1e618961bcfc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        for v25 = 1:v11
            for v26 = 1:v12
                if !isequal(v0[v26,v25],Inf)
                    v2[v26,v25] := v1[v26,v25]
                end
            end
        end
        return v3,v4,v5,v0,v6,v2,v7,v8,v9,v1,v10
    end
end)

# block kernel 17
# arguments: ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#30895_alt#30898_stored#30914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_in_dense#30901 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#30917 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30918 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30919 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_prev#30894_prev#30921, ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_in_dense#30901, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, #push_pull_condition#30919, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9c8b73469bb54a5985955ebfaf0c9e93(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0.0
        v12[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v13 .= 0.0
        v13[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v12[] <= v13[])
        return v6,v7,v3,v0,v8,v9,v1,v5,v10,v14,v11,v4
    end
end)

# block kernel 18
# arguments: ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_in_dense#30901 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#31639 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ##D_prev#30894_prev#30921, ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_in_dense#30901, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.ShortCircuitScalar{Inf, Float64}()
        v13 = 1
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_e73c697abd0a446dac143b6884cb5df4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= Inf
        for v29 = 1:v13
            for v30 = 1:v15
                v12 .= Inf
                for v31 = 1:v14
                    v12[] <<min>>= (v0[Finch.follow(v31),v29] + v1[v31,v30])
                end
                v11[v30,v29] <<min>>= v12[]
            end
        end
        return v2,v3,v4,v0,v5,v6,v1,v7,v8,v9,v11,v10
    end
end)

# block kernel 19
# arguments: ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_in_dense#30901 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_prev#30894_prev#30921, ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_in_dense#30901, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_df16164cc16a4b8e875732c271dc44be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                if !isequal(v0[v29,v28],Inf)
                    for v30 = 1:v15
                        v11[v30,v28] <<min>>= (v0[v29,v28] + v1[v30,v29])
                    end
                end
            end
        end
        return v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v1
    end
end)

# block kernel 20
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#30894 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#30894_prev#30921 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#30907_stored#30908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#30913_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#30895_alt#30898 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_in_dense#30901 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#30907 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#30909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#30895 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#30894_changed#30924 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#30928 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#30920 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30907_stored#30908, ##G_T#30913_stored#30915, ##active#30895_alt#30898, ##active#30895_in_dense#30901, #D_prev#30894, #G_T#30907, #G_stored#30909, #active#30895, #changed#30920, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
        v17 = 1
        v18 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_33e54bbc361942229b76270ab49ad184(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v31 = 1:v17
            for v32 = 1:v18
                v0[v32,v31] <<min>>= v1[v32,v31]
            end
        end
        v12 .= false
        for v33 = 1:v19
            for v34 = 1:v20
                v12[] |= !isequal(v2[v34,v33],v3[v34,v33])
            end
        end
        v13 .= false
        for v35 = 1:v15
            for v36 = 1:v16
                v13[] |= !isequal(v0[v36,v35],v2[v36,v35])
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= Finch.or(v12[],v13[])
        return v4,v5,v6,v7,v2,v8,v9,v10,v14,v0,v11
    end
end)

# block kernel 21
# arguments: ##active#30895_in_dense#30901 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#30895_in_alt#30906 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#30895_in_alt#30906, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_51ebdf984f7d433d8683630f2425588a(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4(1, 1)))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))

function multi_source_sssp(G, S)
    local D, _changed_30938, _D_prev_30894, _init_arg_30896, _init_arg_30897, _active_30895, D_new, _init_arg_30899, _init_arg_30900, __active_30895_alt_30898, __active_30895_in_dense_30901, _changed_30929, _G_T_30907, _G_stored_30909, __G_T_30907_stored_30908, __G_T_30913_stored_30915, _changed_30920, __D_prev_30894_prev_30921, __active_30895_nnz_30904, __active_30895_use_dense_30902, __active_30895_to_sparse_30903, __active_30895_stored_30905, _push_pull_cost_30910, _push_pull_cost_30911, _push_pull_condition_30912, _short_circuit_31506, ___active_30895_alt_30898_stored_30914, _push_pull_cost_30917, _push_pull_cost_30918, _push_pull_condition_30919, _short_circuit_31639, __D_prev_30894_changed_30924, _D_changed_30928, __active_30895_in_alt_30906
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _changed_30938 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_changed_30938, D, G, ) = kernel_b595319389ff49349c8b82d2883d7433(S, G, D, _changed_30938, finch_size(S, 0), finch_size(S, 1))
    while _changed_30938[]
        _changed_30938 = glam_release!(_changed_30938, glam_args)
        _D_prev_30894 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_30896 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_30897 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_prev_30894, _init_arg_30896, _init_arg_30897, D, G, ) = kernel_a037e3e1c89142cab7da1717b64288a4(D, G, _D_prev_30894, _init_arg_30896, _init_arg_30897, finch_size(D, 0), finch_size(D, 1))
        _active_30895 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_30896[]) * Int(_init_arg_30897[]))), Int(_init_arg_30897[])), Int(_init_arg_30896[])))
        _init_arg_30896 = glam_release!(_init_arg_30896, glam_args)
        _init_arg_30897 = glam_release!(_init_arg_30897, glam_args)
        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_30899 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_30900 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_prev_30894, _init_arg_30899, _init_arg_30900, D, G, ) = kernel_8ef59bd34f904dccb55527892bc69795(D, G, _active_30895, _D_prev_30894, D_new, _init_arg_30899, _init_arg_30900, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
        _active_30895 = glam_release!(_active_30895, glam_args)
        D_new = glam_release!(D_new, glam_args)
        __active_30895_alt_30898 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_30899[]) * Int(_init_arg_30900[]))), Int(_init_arg_30900[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30899[]) + 1)), zeros(Bool, Int(_init_arg_30899[]) * Int(_init_arg_30900[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30899[])))
        _init_arg_30899 = glam_release!(_init_arg_30899, glam_args)
        _init_arg_30900 = glam_release!(_init_arg_30900, glam_args)
        __active_30895_in_dense_30901 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _changed_30929 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _changed_30929, D, G, ) = kernel_db2ef5105bb44823a93caa1f1360c837(__active_30895_alt_30898, _D_prev_30894, D, G, __active_30895_in_dense_30901, _changed_30929)
        while _changed_30929[]
            _changed_30929 = glam_release!(_changed_30929, glam_args)
            _active_30895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_30894, 0), finch_size(_D_prev_30894, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_30894, 0), finch_size(_D_prev_30894, 1), ))
            (__active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _active_30895, D, G, ) = kernel_0232f7c0aa6f4b00ab5e1d374ca2fd40(_D_prev_30894, D, G, __active_30895_alt_30898, __active_30895_in_dense_30901, _active_30895, D_new, finch_size(_D_prev_30894, 0), finch_size(_D_prev_30894, 1), finch_size(G, 1), finch_size(_active_30895, 0), finch_size(_active_30895, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            D_new = glam_release!(D_new, glam_args)
            _G_T_30907 = glam_transpose(G, (1, 0,))
            _G_stored_30909 = glam_dimension_size(G, 1)
            __G_T_30907_stored_30908 = glam_dimension_size(_G_T_30907, 1)
            __G_T_30913_stored_30915 = glam_dimension_size(_G_T_30907, 1)
            _changed_30920 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, _changed_30920, D, G, ) = kernel_706f117c72ec4cad8f680a758ff8e824(__G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, G, _changed_30920)
            while _changed_30920[]
                _changed_30920 = glam_release!(_changed_30920, glam_args)
                __D_prev_30894_prev_30921 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_30894, 0), finch_size(_D_prev_30894, 1), ))
                (__D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, G, ) = kernel_d3ba01187b5d4c0d97d114af87b20cfc(_D_prev_30894, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _G_T_30907, _G_stored_30909, _active_30895, D, G, __D_prev_30894_prev_30921, finch_size(_D_prev_30894, 0), finch_size(_D_prev_30894, 1))
                if __active_30895_in_dense_30901[]
                    __active_30895_in_dense_30901 = glam_release!(__active_30895_in_dense_30901, glam_args)
                    _active_30895 = glam_release!(_active_30895, glam_args)
                    _active_30895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_30894, 0), finch_size(_D_prev_30894, 1), ))
                    __active_30895_nnz_30904 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_30895_use_dense_30902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_30895_to_sparse_30903 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_to_sparse_30903, __active_30895_use_dense_30902, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, G, ) = kernel_2a47d6b3a73f42e8b2424d16a8944a98(_D_prev_30894, D, __D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, _G_T_30907, _G_stored_30909, G, _active_30895, __active_30895_nnz_30904, __active_30895_use_dense_30902, __active_30895_to_sparse_30903, finch_size(_D_prev_30894, 0), finch_size(_D_prev_30894, 1), finch_size(_active_30895, 0), finch_size(_active_30895, 1))
                    __active_30895_nnz_30904 = glam_release!(__active_30895_nnz_30904, glam_args)
                    if __active_30895_to_sparse_30903[]
                        __active_30895_to_sparse_30903 = glam_release!(__active_30895_to_sparse_30903, glam_args)
                        __active_30895_alt_30898 = glam_release!(__active_30895_alt_30898, glam_args)
                        __active_30895_alt_30898 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_active_30895, 0), finch_size(_active_30895, 1), ))
                        (__D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_use_dense_30902, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, G, ) = kernel_1ad202697a1d4c00a94da0872ef4a6cf(_active_30895, __D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_use_dense_30902, _D_prev_30894, _G_T_30907, _G_stored_30909, D, G, __active_30895_alt_30898, finch_size(_active_30895, 0), finch_size(_active_30895, 1))
                    else
                        __active_30895_to_sparse_30903 = glam_release!(__active_30895_to_sparse_30903, glam_args)
                    end
                else
                    __active_30895_in_dense_30901 = glam_release!(__active_30895_in_dense_30901, glam_args)
                    __active_30895_alt_30898 = glam_release!(__active_30895_alt_30898, glam_args)
                    __active_30895_alt_30898 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_30894, 0), finch_size(_D_prev_30894, 1), ))
                    (__D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, G, ) = kernel_6c287b7bda9942148ae118beea0a423f(_D_prev_30894, D, __D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, _G_T_30907, _G_stored_30909, _active_30895, G, __active_30895_alt_30898, finch_size(_D_prev_30894, 0), finch_size(_D_prev_30894, 1))
                    __active_30895_stored_30905 = glam_dimension_size(__active_30895_alt_30898, 1)
                    __active_30895_use_dense_30902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_use_dense_30902, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, G, ) = kernel_0dfc0b0512284b2ab6dc4902e866e6a6(__active_30895_stored_30905, __active_30895_alt_30898, __D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, G, __active_30895_use_dense_30902)
                    __active_30895_stored_30905 = glam_release!(__active_30895_stored_30905, glam_args)
                    if __active_30895_use_dense_30902[]
                        _active_30895 = glam_release!(_active_30895, glam_args)
                        _active_30895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_30895_alt_30898, 0), finch_size(__active_30895_alt_30898, 1), ))
                        (__D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_use_dense_30902, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, G, ) = kernel_9d907a05eeab4f35957fd1703c0df2b2(__active_30895_alt_30898, __D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_use_dense_30902, _D_prev_30894, _G_T_30907, _G_stored_30909, D, G, _active_30895, finch_size(__active_30895_alt_30898, 0), finch_size(__active_30895_alt_30898, 1))
                    end
                end
                __active_30895_in_dense_30901 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, __active_30895_use_dense_30902, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, G, ) = kernel_7d723874659045638663a4e7b4bd0027(__active_30895_use_dense_30902, __D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, G, __active_30895_in_dense_30901)
                if __active_30895_use_dense_30902[]
                    __active_30895_use_dense_30902 = glam_release!(__active_30895_use_dense_30902, glam_args)
                    _push_pull_cost_30910 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_30911 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_condition_30912 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, _push_pull_condition_30912, D, G, ) = kernel_e1d8c39fb1684d3b8db3372554e6e412(_active_30895, D, _D_prev_30894, _G_T_30907, __G_T_30907_stored_30908, G, _G_stored_30909, __D_prev_30894_prev_30921, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _push_pull_cost_30910, _push_pull_cost_30911, _push_pull_condition_30912, finch_size(_active_30895, 0), finch_size(_active_30895, 1))
                    _push_pull_cost_30910 = glam_release!(_push_pull_cost_30910, glam_args)
                    _push_pull_cost_30911 = glam_release!(_push_pull_cost_30911, glam_args)
                    if _push_pull_condition_30912[]
                        _push_pull_condition_30912 = glam_release!(_push_pull_condition_30912, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_30895, 0), finch_size(_G_T_30907, 0), ))
                        _short_circuit_31506 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, D_new, G, ) = kernel_28d72cf02e02460d813fbcfcaa6635aa(_active_30895, _G_T_30907, __D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _G_stored_30909, D, G, D_new, _short_circuit_31506, finch_size(_active_30895, 0), finch_size(_active_30895, 1), finch_size(_G_T_30907, 0))
                        _short_circuit_31506 = glam_release!(_short_circuit_31506, glam_args)
                    else
                        _push_pull_condition_30912 = glam_release!(_push_pull_condition_30912, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_30895, 0), finch_size(G, 1), ))
                        (__D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, D_new, G, ) = kernel_5c4973a9fee944ff80476dbbeb6a6702(_active_30895, G, __D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _G_T_30907, _G_stored_30909, D, D_new, finch_size(_active_30895, 0), finch_size(_active_30895, 1), finch_size(G, 1))
                    end
                else
                    __active_30895_use_dense_30902 = glam_release!(__active_30895_use_dense_30902, glam_args)
                    (__D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, G, ) = kernel_39ad92bf40ca46a3bafc1e618961bcfc(__active_30895_alt_30898, D, _D_prev_30894, __D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_in_dense_30901, _G_T_30907, _G_stored_30909, _active_30895, G, finch_size(__active_30895_alt_30898, 0), finch_size(__active_30895_alt_30898, 1))
                    ___active_30895_alt_30898_stored_30914 = glam_dimension_size(__active_30895_alt_30898, 1)
                    _push_pull_cost_30917 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_cost_30918 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _push_pull_condition_30919 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, _push_pull_condition_30919, D, G, ) = kernel_9c8b73469bb54a5985955ebfaf0c9e93(__active_30895_alt_30898, _G_T_30907, ___active_30895_alt_30898_stored_30914, __G_T_30913_stored_30915, G, _G_stored_30909, __D_prev_30894_prev_30921, __G_T_30907_stored_30908, __active_30895_in_dense_30901, _D_prev_30894, _active_30895, D, _push_pull_cost_30917, _push_pull_cost_30918, _push_pull_condition_30919)
                    ___active_30895_alt_30898_stored_30914 = glam_release!(___active_30895_alt_30898_stored_30914, glam_args)
                    _push_pull_cost_30917 = glam_release!(_push_pull_cost_30917, glam_args)
                    _push_pull_cost_30918 = glam_release!(_push_pull_cost_30918, glam_args)
                    if _push_pull_condition_30919[]
                        _push_pull_condition_30919 = glam_release!(_push_pull_condition_30919, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_30895_alt_30898, 0), finch_size(_G_T_30907, 0), ))
                        _short_circuit_31639 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (__D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, D_new, G, ) = kernel_e73c697abd0a446dac143b6884cb5df4(__active_30895_alt_30898, _G_T_30907, __D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_in_dense_30901, _D_prev_30894, _G_stored_30909, _active_30895, D, G, D_new, _short_circuit_31639, finch_size(__active_30895_alt_30898, 0), finch_size(__active_30895_alt_30898, 1), finch_size(_G_T_30907, 0))
                        _short_circuit_31639 = glam_release!(_short_circuit_31639, glam_args)
                    else
                        _push_pull_condition_30919 = glam_release!(_push_pull_condition_30919, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_30895_alt_30898, 0), finch_size(G, 1), ))
                        (__D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, D_new, G, ) = kernel_df16164cc16a4b8e875732c271dc44be(__active_30895_alt_30898, G, __D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_in_dense_30901, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, D, D_new, finch_size(__active_30895_alt_30898, 0), finch_size(__active_30895_alt_30898, 1), finch_size(G, 1))
                    end
                end
                __D_prev_30894_changed_30924 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_changed_30928 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _changed_30920 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _D_prev_30894, _G_T_30907, _G_stored_30909, _active_30895, _changed_30920, D, G, ) = kernel_33e54bbc361942229b76270ab49ad184(D, D_new, _D_prev_30894, __D_prev_30894_prev_30921, __G_T_30907_stored_30908, __G_T_30913_stored_30915, __active_30895_alt_30898, __active_30895_in_dense_30901, _G_T_30907, _G_stored_30909, _active_30895, G, __D_prev_30894_changed_30924, _D_changed_30928, _changed_30920, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(_D_prev_30894, 0), finch_size(_D_prev_30894, 1))
                __D_prev_30894_changed_30924 = glam_release!(__D_prev_30894_changed_30924, glam_args)
                __D_prev_30894_prev_30921 = glam_release!(__D_prev_30894_prev_30921, glam_args)
                _D_changed_30928 = glam_release!(_D_changed_30928, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_30920 = glam_release!(_changed_30920, glam_args)
            break
        end
        _changed_30929 = glam_release!(_changed_30929, glam_args)
        __active_30895_in_alt_30906 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_30895_in_alt_30906, D, ) = kernel_51ebdf984f7d433d8683630f2425588a(__active_30895_in_dense_30901, D, __active_30895_in_alt_30906)
        __active_30895_alt_30898 = glam_release!(__active_30895_alt_30898, glam_args)
        __active_30895_in_dense_30901 = glam_release!(__active_30895_in_dense_30901, glam_args)
        _D_prev_30894 = glam_release!(_D_prev_30894, glam_args)
        _active_30895 = glam_release!(_active_30895, glam_args)
        if __active_30895_in_alt_30906[]
            __active_30895_in_alt_30906 = glam_release!(__active_30895_in_alt_30906, glam_args)
        else
            __active_30895_in_alt_30906 = glam_release!(__active_30895_in_alt_30906, glam_args)
        end
        break
    end
    _changed_30938 = glam_release!(_changed_30938, glam_args)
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
