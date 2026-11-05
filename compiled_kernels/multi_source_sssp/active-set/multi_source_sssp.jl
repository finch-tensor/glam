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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_stored#28785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_use_dense#28782 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#28841 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28775_nnz#28784, ##active#28775_stored#28785, ##active#28775_to_sparse#28783, ##active#28775_use_dense#28782, #changed#28841, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_d1bdd95c6bd84f17987ac6d924a9c463(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v6 .= Inf
        for v14 = 1:v8
            for v15 = 1:v9
                v6[v15,v14] <<Finch.initwrite(Inf)>>= ifelse(v0[v15,v14],0.0,Inf)
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= true
        return v1,v2,v3,v4,v7,v6,v5
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_stored#28785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_use_dense#28782 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28774 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#28776 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28777 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#28775_nnz#28784, ##active#28775_stored#28785, ##active#28775_to_sparse#28783, ##active#28775_use_dense#28782, #D_prev#28774, #init_arg#28776, #init_arg#28777, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_2cabfbbe1a1b4b8eb00e551c0fce8ab6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v6 .= Inf
        for v15 = 1:v9
            for v16 = 1:v10
                v6[v16,v15] <<Finch.initwrite(Inf)>>= v0[v16,v15]
            end
        end
        v7 .= 0
        v7[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v8 .= 0
        v8[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v3,v4,v6,v7,v8,v0,v5
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28775 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_stored#28785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_use_dense#28782 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#28774 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#28779 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#28780 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#28775_nnz#28784, ##active#28775_stored#28785, ##active#28775_to_sparse#28783, ##active#28775_use_dense#28782, #D_prev#28774, #init_arg#28779, #init_arg#28780, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
        v12 = 1
        v14 = 1
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_0ab2a616fa4b42f59c16f351627b3b28(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14,v19,v20)
        v8 .= Inf
        for v21 = 1:v11
            for v22 = 1:v12
                if !isequal(v0[v22,v21],Inf)
                    for v23 = 1:v14
                        v8[v23,v21] <<min>>= (v0[v22,v21] + v1[v23,v22])
                    end
                end
            end
        end
        for v24 = 1:v19
            for v25 = 1:v20
                v0[v25,v24] <<min>>= v8[v25,v24]
            end
        end
        v9 .= 0
        v9[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v2,1)
        return v3,v4,v5,v6,v7,v9,v10,v0,v1
    end
end)

# block kernel 3
# arguments: ##active#28775_alt#28778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_stored#28785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_use_dense#28782 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#28774 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_in_dense#28781 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#28818 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28775_alt#28778, ##active#28775_in_dense#28781, ##active#28775_nnz#28784, ##active#28775_stored#28785, ##active#28775_to_sparse#28783, ##active#28775_use_dense#28782, #D_prev#28774, #changed#28818, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9fb0cb0eb03e414891bcd99181383a27(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= true
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= true
        return v0,v8,v1,v2,v3,v4,v5,v9,v6,v7
    end
end)

# block kernel 4
# arguments: #D_prev#28774 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_alt#28778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_in_dense#28781 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_stored#28785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_use_dense#28782 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#28775 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#28787 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28775_alt#28778, ##active#28775_in_dense#28781, ##active#28775_nnz#28784, ##active#28775_stored#28785, ##active#28775_to_sparse#28783, ##active#28775_use_dense#28782, #D_prev#28774, #active#28775, #changed#28787, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v17 = 1
        v20 = 1
        v21 = 1
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_d5777213e5b44d1cb58c3ef17979e4a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v17,v20,v21,v22,v23)
        v9 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                v9[v25,v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v25,v24],v1[v25,v24]),v1[v25,v24],Inf)
            end
        end
        for v26 = 1:v20
            for v27 = 1:v21
                if !isequal(v9[v27,v26],Inf)
                    v0[v27,v26] := v1[v27,v26]
                end
            end
        end
        v10 .= Inf
        for v28 = 1:v20
            for v29 = 1:v21
                if !isequal(v9[v29,v28],Inf)
                    for v30 = 1:v17
                        v10[v30,v28] <<min>>= (v9[v29,v28] + v2[v30,v29])
                    end
                end
            end
        end
        for v31 = 1:v22
            for v32 = 1:v23
                v1[v32,v31] <<min>>= v10[v32,v31]
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= true
        return v3,v4,v5,v6,v7,v8,v0,v9,v11,v1,v10,v2
    end
end)

# block kernel 5
# arguments: ##active#28775_alt#28778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_in_dense#28781 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_stored#28785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_use_dense#28782 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#28774 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28775 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_alt#28778_prev#28788 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_in_dense#28781_prev#28792 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_nnz#28784_prev#28794 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#28775_stored#28785_prev#28796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#28775_to_sparse#28783_prev#28798 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_use_dense#28782_prev#28800 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#28774_prev#28802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_prev#28806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28810 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#28814 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ###active#28775_alt#28778_prev#28788, ###active#28775_in_dense#28781_prev#28792, ###active#28775_nnz#28784_prev#28794, ###active#28775_stored#28785_prev#28796, ###active#28775_to_sparse#28783_prev#28798, ###active#28775_use_dense#28782_prev#28800, ##D_prev#28774_prev#28802, ##active#28775_alt#28778, ##active#28775_in_dense#28781, ##active#28775_nnz#28784, ##active#28775_prev#28806, ##active#28775_stored#28785, ##active#28775_to_sparse#28783, #D_new_prev#28814, #D_prev#28774, #D_prev#28810, #active#28775, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = 1
        v22 = 1
        v23 = 1
        v24 = 1
        v25 = 1
        v26 = 1
        v27 = 1
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_d31a89f822c943bbada78b992a6d7701(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v11 .= Inf
        for v43 = 1:v21
            for v44 = 1:v22
                if !isequal(v0[v44,v43],Inf)
                    v11[v44,v43] <<Finch.initwrite(Inf)>>= v0[v44,v43]
                end
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v1[]
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= v2[]
        v14 .= 0.0
        v14[] <<Finch.initwrite(0.0)>>= v3[]
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v4[]
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v5[]
        v17 .= Inf
        for v45 = 1:v23
            for v46 = 1:v24
                v17[v46,v45] <<Finch.initwrite(Inf)>>= v6[v46,v45]
            end
        end
        v18 .= Inf
        for v47 = 1:v25
            for v48 = 1:v26
                v18[v48,v47] <<Finch.initwrite(Inf)>>= v7[v48,v47]
            end
        end
        v19 .= Inf
        for v49 = 1:v27
            for v50 = 1:v28
                v19[v50,v49] <<Finch.initwrite(Inf)>>= v8[v50,v49]
            end
        end
        v20 .= Inf
        for v51 = 1:v29
            for v52 = 1:v30
                v20[v52,v51] <<Finch.initwrite(Inf)>>= v9[v52,v51]
            end
        end
        return v11,v12,v13,v14,v15,v16,v17,v0,v1,v2,v18,v3,v4,v20,v6,v19,v7,v8,v10
    end
end)

# block kernel 6
# arguments: #D_prev#28774 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_alt#28778_prev#28788 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_in_dense#28781_prev#28792 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_nnz#28784_prev#28794 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#28775_stored#28785_prev#28796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#28775_to_sparse#28783_prev#28798 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_use_dense#28782_prev#28800 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#28774_prev#28802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_alt#28778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_prev#28806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_stored#28785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#28814 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28810 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28775 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_use_dense#28782 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#28775_alt#28778_prev#28788, ###active#28775_in_dense#28781_prev#28792, ###active#28775_nnz#28784_prev#28794, ###active#28775_stored#28785_prev#28796, ###active#28775_to_sparse#28783_prev#28798, ###active#28775_use_dense#28782_prev#28800, ##D_prev#28774_prev#28802, ##active#28775_alt#28778, ##active#28775_nnz#28784, ##active#28775_prev#28806, ##active#28775_stored#28785, ##active#28775_to_sparse#28783, ##active#28775_use_dense#28782, #D_new_prev#28814, #D_prev#28774, #D_prev#28810, #active#28775, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v20 = 1
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_6e90f63c741e40499ee2e41904da672c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v37,v38)
        v15 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                v15[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v40,v39],v1[v40,v39]),v1[v40,v39],Inf)
            end
        end
        v16 .= 0
        for v41 = 1:v37
            for v42 = 1:v38
                v16[] += !isequal(v15[v42,v41],Inf)
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * (finch_size(v15,0) * finch_size(v15,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v18,v17,v12,v0,v13,v15,v1,v14
    end
end)

# block kernel 7
# arguments: #active#28775 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_alt#28778_prev#28788 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_in_dense#28781_prev#28792 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_nnz#28784_prev#28794 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#28775_stored#28785_prev#28796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#28775_to_sparse#28783_prev#28798 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_use_dense#28782_prev#28800 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#28774_prev#28802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_prev#28806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_stored#28785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_use_dense#28782 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#28814 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28774 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28810 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_alt#28778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###active#28775_alt#28778_prev#28788, ###active#28775_in_dense#28781_prev#28792, ###active#28775_nnz#28784_prev#28794, ###active#28775_stored#28785_prev#28796, ###active#28775_to_sparse#28783_prev#28798, ###active#28775_use_dense#28782_prev#28800, ##D_prev#28774_prev#28802, ##active#28775_alt#28778, ##active#28775_nnz#28784, ##active#28775_prev#28806, ##active#28775_stored#28785, ##active#28775_to_sparse#28783, ##active#28775_use_dense#28782, #D_new_prev#28814, #D_prev#28774, #D_prev#28810, #active#28775, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_8cbaf646f1924db3ac9cf03ef2d0d414(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                if !isequal(v0[v40,v39],Inf)
                    v18[v40,v39] <<Finch.initwrite(Inf)>>= v0[v40,v39]
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17
    end
end)

# block kernel 8
# arguments: #D_prev#28774 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_alt#28778_prev#28788 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_in_dense#28781_prev#28792 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_nnz#28784_prev#28794 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#28775_stored#28785_prev#28796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#28775_to_sparse#28783_prev#28798 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_use_dense#28782_prev#28800 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#28774_prev#28802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_prev#28806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#28814 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28810 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28775 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_alt#28778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###active#28775_alt#28778_prev#28788, ###active#28775_in_dense#28781_prev#28792, ###active#28775_nnz#28784_prev#28794, ###active#28775_stored#28785_prev#28796, ###active#28775_to_sparse#28783_prev#28798, ###active#28775_use_dense#28782_prev#28800, ##D_prev#28774_prev#28802, ##active#28775_alt#28778, ##active#28775_nnz#28784, ##active#28775_prev#28806, ##active#28775_to_sparse#28783, #D_new_prev#28814, #D_prev#28774, #D_prev#28810, #active#28775, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_9dcf66ab205f43d9b45f001f6cda3b26(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                if !isequal(ifelse(!isequal(v0[v38,v37],v1[v38,v37]),v1[v38,v37],Inf),Inf)
                    v16[v38,v37] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v38,v37],v1[v38,v37]),v1[v38,v37],Inf)
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v0,v13,v14,v1,v15
    end
end)

# block kernel 9
# arguments: ##active#28775_stored#28785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28775_alt#28778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_alt#28778_prev#28788 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_in_dense#28781_prev#28792 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_nnz#28784_prev#28794 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#28775_stored#28785_prev#28796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#28775_to_sparse#28783_prev#28798 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_use_dense#28782_prev#28800 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#28774_prev#28802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_prev#28806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#28814 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28774 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28810 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28775 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_use_dense#28782 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#28775_alt#28778_prev#28788, ###active#28775_in_dense#28781_prev#28792, ###active#28775_nnz#28784_prev#28794, ###active#28775_stored#28785_prev#28796, ###active#28775_to_sparse#28783_prev#28798, ###active#28775_use_dense#28782_prev#28800, ##D_prev#28774_prev#28802, ##active#28775_alt#28778, ##active#28775_nnz#28784, ##active#28775_prev#28806, ##active#28775_stored#28785, ##active#28775_to_sparse#28783, ##active#28775_use_dense#28782, #D_new_prev#28814, #D_prev#28774, #D_prev#28810, #active#28775, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_509b11fe5c034c15a2d17133f0563d03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v0,v11,v18,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 10
# arguments: ##active#28775_alt#28778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_alt#28778_prev#28788 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_in_dense#28781_prev#28792 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_nnz#28784_prev#28794 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#28775_stored#28785_prev#28796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#28775_to_sparse#28783_prev#28798 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_use_dense#28782_prev#28800 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#28774_prev#28802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_prev#28806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_stored#28785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_use_dense#28782 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#28814 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28774 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28810 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#28775 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ###active#28775_alt#28778_prev#28788, ###active#28775_in_dense#28781_prev#28792, ###active#28775_nnz#28784_prev#28794, ###active#28775_stored#28785_prev#28796, ###active#28775_to_sparse#28783_prev#28798, ###active#28775_use_dense#28782_prev#28800, ##D_prev#28774_prev#28802, ##active#28775_alt#28778, ##active#28775_nnz#28784, ##active#28775_prev#28806, ##active#28775_stored#28785, ##active#28775_to_sparse#28783, ##active#28775_use_dense#28782, #D_new_prev#28814, #D_prev#28774, #D_prev#28810, #active#28775, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_07bfa3004aff4d8a9317e04bfa5edc1c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= Inf
        for v39 = 1:v19
            for v40 = 1:v20
                v18[v40,v39] <<Finch.initwrite(Inf)>>= v0[v40,v39]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15,v18,v16,v17
    end
end)

# block kernel 11
# arguments: ##active#28775_use_dense#28782 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_alt#28778_prev#28788 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_in_dense#28781_prev#28792 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_nnz#28784_prev#28794 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#28775_stored#28785_prev#28796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#28775_to_sparse#28783_prev#28798 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_use_dense#28782_prev#28800 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#28774_prev#28802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_alt#28778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_prev#28806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_stored#28785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#28814 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28774 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28810 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28775 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_in_dense#28781 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#28775_alt#28778_prev#28788, ###active#28775_in_dense#28781_prev#28792, ###active#28775_nnz#28784_prev#28794, ###active#28775_stored#28785_prev#28796, ###active#28775_to_sparse#28783_prev#28798, ###active#28775_use_dense#28782_prev#28800, ##D_prev#28774_prev#28802, ##active#28775_alt#28778, ##active#28775_in_dense#28781, ##active#28775_nnz#28784, ##active#28775_prev#28806, ##active#28775_stored#28785, ##active#28775_to_sparse#28783, ##active#28775_use_dense#28782, #D_new_prev#28814, #D_prev#28774, #D_prev#28810, #active#28775, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e6bec51a27824f01a6735cd89e64c8c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 12
# arguments: #active#28775 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28774 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_alt#28778_prev#28788 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_in_dense#28781_prev#28792 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_nnz#28784_prev#28794 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#28775_stored#28785_prev#28796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#28775_to_sparse#28783_prev#28798 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_use_dense#28782_prev#28800 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#28774_prev#28802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_alt#28778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_in_dense#28781 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_prev#28806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_stored#28785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_use_dense#28782 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#28814 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28810 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ###active#28775_alt#28778_prev#28788, ###active#28775_in_dense#28781_prev#28792, ###active#28775_nnz#28784_prev#28794, ###active#28775_stored#28785_prev#28796, ###active#28775_to_sparse#28783_prev#28798, ###active#28775_use_dense#28782_prev#28800, ##D_prev#28774_prev#28802, ##active#28775_alt#28778, ##active#28775_in_dense#28781, ##active#28775_nnz#28784, ##active#28775_prev#28806, ##active#28775_stored#28785, ##active#28775_to_sparse#28783, ##active#28775_use_dense#28782, #D_new_prev#28814, #D_prev#28774, #D_prev#28810, #active#28775, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = 1
        v22 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_30e448eb2fa74d3fbfdbd6b60e2d2beb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v28)
        for v43 = 1:v21
            for v44 = 1:v22
                if !isequal(v0[v44,v43],Inf)
                    v2[v44,v43] := v1[v44,v43]
                end
            end
        end
        v20 .= Inf
        for v45 = 1:v21
            for v46 = 1:v22
                if !isequal(v0[v46,v45],Inf)
                    for v47 = 1:v28
                        v20[v47,v45] <<min>>= (v0[v46,v45] + v3[v47,v46])
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v2,v19,v0,v1,v20,v3
    end
end)

# block kernel 13
# arguments: ##active#28775_alt#28778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28774 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_alt#28778_prev#28788 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_in_dense#28781_prev#28792 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_nnz#28784_prev#28794 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#28775_stored#28785_prev#28796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#28775_to_sparse#28783_prev#28798 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_use_dense#28782_prev#28800 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#28774_prev#28802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_in_dense#28781 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_prev#28806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_stored#28785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_use_dense#28782 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_prev#28814 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28810 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28775 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ###active#28775_alt#28778_prev#28788, ###active#28775_in_dense#28781_prev#28792, ###active#28775_nnz#28784_prev#28794, ###active#28775_stored#28785_prev#28796, ###active#28775_to_sparse#28783_prev#28798, ###active#28775_use_dense#28782_prev#28800, ##D_prev#28774_prev#28802, ##active#28775_alt#28778, ##active#28775_in_dense#28781, ##active#28775_nnz#28784, ##active#28775_prev#28806, ##active#28775_stored#28785, ##active#28775_to_sparse#28783, ##active#28775_use_dense#28782, #D_new_prev#28814, #D_prev#28774, #D_prev#28810, #active#28775, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = 1
        v22 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_55924521dc58464eb208d242a7e28805(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v28)
        for v43 = 1:v21
            for v44 = 1:v22
                if !isequal(v0[v44,v43],Inf)
                    v2[v44,v43] := v1[v44,v43]
                end
            end
        end
        v20 .= Inf
        for v45 = 1:v21
            for v46 = 1:v22
                if !isequal(v0[v46,v45],Inf)
                    for v47 = 1:v28
                        v20[v47,v45] <<min>>= (v0[v46,v45] + v3[v47,v46])
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v2,v18,v19,v1,v20,v3
    end
end)

# block kernel 14
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_alt#28778 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_alt#28778_prev#28788 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_in_dense#28781 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_in_dense#28781_prev#28792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_nnz#28784 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#28775_nnz#28784_prev#28794 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#28775_stored#28785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#28775_stored#28785_prev#28796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#28775_to_sparse#28783 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_to_sparse#28783_prev#28798 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_use_dense#28782 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_use_dense#28782_prev#28800 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#28774 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#28774_prev#28802 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#28775 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_prev#28806 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#28810 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#28814 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#28775_alt#28778_changed#28791 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_in_dense#28781_changed#28793 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_nnz#28784_changed#28795 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_stored#28785_changed#28797 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_to_sparse#28783_changed#28799 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#28775_use_dense#28782_changed#28801 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#28774_changed#28805 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#28775_changed#28809 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#28813 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#28817 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#28787 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28775_alt#28778, ##active#28775_in_dense#28781, ##active#28775_nnz#28784, ##active#28775_stored#28785, ##active#28775_to_sparse#28783, ##active#28775_use_dense#28782, #D_prev#28774, #active#28775, #changed#28787, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = 1
        v33 = 1
        v34 = 1
        v35 = 1
        v36 = 1
        v37 = 1
        v40 = 1
        v41 = 1
        v44 = 1
        v45 = 1
    Finch.@finch_kernel function kernel_b41b4ff147e248c984e9bb53d6025713(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v40,v41,v44,v45)
        for v54 = 1:v34
            for v55 = 1:v35
                v0[v55,v54] <<min>>= v1[v55,v54]
            end
        end
        v21 .= false
        for v56 = 1:v36
            for v57 = 1:v37
                v21[] |= !isequal(v2[v57,v56],v3[v57,v56])
            end
        end
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !isequal(v4[],v5[])
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !isequal(v6[],v7[])
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !isequal(v8[],v9[])
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !isequal(v10[],v11[])
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= !isequal(v12[],v13[])
        v27 .= false
        for v58 = 1:v40
            for v59 = 1:v41
                v27[] |= !isequal(v14[v59,v58],v15[v59,v58])
            end
        end
        v28 .= false
        for v60 = 1:v44
            for v61 = 1:v45
                v28[] |= !isequal(v16[v61,v60],v17[v61,v60])
            end
        end
        v29 .= false
        for v62 = 1:v32
            for v63 = 1:v33
                v29[] |= !isequal(v0[v63,v62],v18[v63,v62])
            end
        end
        v30 .= false
        for v64 = 1:v34
            for v65 = 1:v35
                v30[] |= !isequal(v1[v65,v64],v19[v65,v64])
            end
        end
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(v21[],v22[]),v23[]),v24[]),v25[]),v26[]),v27[]),v28[]),v29[]),v30[])
        return v2,v4,v6,v8,v10,v12,v14,v16,v31,v0,v1,v20
    end
end)

# block kernel 15
# arguments: ##active#28775_in_dense#28781 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#28775_in_alt#28786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#28775_in_alt#28786, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_80a33f77497f4905aa0084438f459442(v0,v1,v2)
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
    local D, _changed_28841, __active_28775_nnz_28784, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_prev_28774, _init_arg_28776, _init_arg_28777, _active_28775, D_new, _init_arg_28779, _init_arg_28780, __active_28775_alt_28778, __active_28775_in_dense_28781, _changed_28818, _changed_28787, ___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_prev_28806, _D_prev_28810, _D_new_prev_28814, ___active_28775_alt_28778_changed_28791, ___active_28775_in_dense_28781_changed_28793, ___active_28775_nnz_28784_changed_28795, ___active_28775_stored_28785_changed_28797, ___active_28775_to_sparse_28783_changed_28799, ___active_28775_use_dense_28782_changed_28801, __D_prev_28774_changed_28805, __active_28775_changed_28809, _D_changed_28813, _D_new_changed_28817, __active_28775_in_alt_28786
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _changed_28841 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (__active_28775_nnz_28784, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _changed_28841, D, G, ) = kernel_d1bdd95c6bd84f17987ac6d924a9c463(S, __active_28775_nnz_28784, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, G, D, _changed_28841, finch_size(S, 0), finch_size(S, 1))
    while _changed_28841[]
        _changed_28841 = glam_release!(_changed_28841, glam_args)
        _D_prev_28774 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_28776 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_28777 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__active_28775_nnz_28784, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_prev_28774, _init_arg_28776, _init_arg_28777, D, G, ) = kernel_2cabfbbe1a1b4b8eb00e551c0fce8ab6(D, __active_28775_nnz_28784, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, G, _D_prev_28774, _init_arg_28776, _init_arg_28777, finch_size(D, 0), finch_size(D, 1))
        _active_28775 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_28776[]) * Int(_init_arg_28777[]))), Int(_init_arg_28777[])), Int(_init_arg_28776[])))
        _init_arg_28776 = glam_release!(_init_arg_28776, glam_args)
        _init_arg_28777 = glam_release!(_init_arg_28777, glam_args)
        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_28779 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_28780 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__active_28775_nnz_28784, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_prev_28774, _init_arg_28779, _init_arg_28780, D, G, ) = kernel_0ab2a616fa4b42f59c16f351627b3b28(D, G, _active_28775, __active_28775_nnz_28784, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_prev_28774, D_new, _init_arg_28779, _init_arg_28780, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
        _active_28775 = glam_release!(_active_28775, glam_args)
        D_new = glam_release!(D_new, glam_args)
        __active_28775_alt_28778 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_28779[]) * Int(_init_arg_28780[]))), Int(_init_arg_28780[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_28779[]) + 1)), zeros(Bool, Int(_init_arg_28779[]) * Int(_init_arg_28780[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_28779[])))
        _init_arg_28779 = glam_release!(_init_arg_28779, glam_args)
        _init_arg_28780 = glam_release!(_init_arg_28780, glam_args)
        __active_28775_in_dense_28781 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _changed_28818 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_28775_alt_28778, __active_28775_in_dense_28781, __active_28775_nnz_28784, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_prev_28774, _changed_28818, D, G, ) = kernel_9fb0cb0eb03e414891bcd99181383a27(__active_28775_alt_28778, __active_28775_nnz_28784, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_prev_28774, D, G, __active_28775_in_dense_28781, _changed_28818)
        while _changed_28818[]
            _changed_28818 = glam_release!(_changed_28818, glam_args)
            _active_28775 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_28774, 0), finch_size(_D_prev_28774, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_28774, 0), finch_size(_D_prev_28774, 1), ))
            _changed_28787 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_28775_alt_28778, __active_28775_in_dense_28781, __active_28775_nnz_28784, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_prev_28774, _active_28775, _changed_28787, D, D_new, G, ) = kernel_d5777213e5b44d1cb58c3ef17979e4a1(_D_prev_28774, D, G, __active_28775_alt_28778, __active_28775_in_dense_28781, __active_28775_nnz_28784, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _active_28775, D_new, _changed_28787, finch_size(_D_prev_28774, 0), finch_size(_D_prev_28774, 1), finch_size(G, 1), finch_size(_active_28775, 0), finch_size(_active_28775, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            while _changed_28787[]
                _changed_28787 = glam_release!(_changed_28787, glam_args)
                ___active_28775_alt_28778_prev_28788 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(__active_28775_alt_28778, 0), finch_size(__active_28775_alt_28778, 1), ))
                ___active_28775_in_dense_28781_prev_28792 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_28775_nnz_28784_prev_28794 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___active_28775_stored_28785_prev_28796 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                ___active_28775_to_sparse_28783_prev_28798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_28775_use_dense_28782_prev_28800 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __D_prev_28774_prev_28802 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_28774, 0), finch_size(_D_prev_28774, 1), ))
                __active_28775_prev_28806 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_28775, 0), finch_size(_active_28775, 1), ))
                _D_prev_28810 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_new_prev_28814 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D_new, 0), finch_size(D_new, 1), ))
                (___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_alt_28778, __active_28775_in_dense_28781, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_stored_28785, __active_28775_to_sparse_28783, _D_new_prev_28814, _D_prev_28774, _D_prev_28810, _active_28775, D, G, ) = kernel_d31a89f822c943bbada78b992a6d7701(__active_28775_alt_28778, __active_28775_in_dense_28781, __active_28775_nnz_28784, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_prev_28774, _active_28775, D, D_new, G, ___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_prev_28806, _D_prev_28810, _D_new_prev_28814, finch_size(__active_28775_alt_28778, 0), finch_size(__active_28775_alt_28778, 1), finch_size(_D_prev_28774, 0), finch_size(_D_prev_28774, 1), finch_size(_active_28775, 0), finch_size(_active_28775, 1), finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                D_new = glam_release!(D_new, glam_args)
                if __active_28775_in_dense_28781[]
                    __active_28775_in_dense_28781 = glam_release!(__active_28775_in_dense_28781, glam_args)
                    _active_28775 = glam_release!(_active_28775, glam_args)
                    _active_28775 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_28774, 0), finch_size(_D_prev_28774, 1), ))
                    __active_28775_nnz_28784 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_28775_use_dense_28782 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_28775_to_sparse_28783 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_alt_28778, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_new_prev_28814, _D_prev_28774, _D_prev_28810, _active_28775, D, G, ) = kernel_6e90f63c741e40499ee2e41904da672c(_D_prev_28774, D, ___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_alt_28778, __active_28775_prev_28806, __active_28775_stored_28785, _D_new_prev_28814, _D_prev_28810, G, _active_28775, __active_28775_nnz_28784, __active_28775_use_dense_28782, __active_28775_to_sparse_28783, finch_size(_D_prev_28774, 0), finch_size(_D_prev_28774, 1), finch_size(_active_28775, 0), finch_size(_active_28775, 1))
                    if __active_28775_to_sparse_28783[]
                        __active_28775_alt_28778 = glam_release!(__active_28775_alt_28778, glam_args)
                        __active_28775_alt_28778 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_active_28775, 0), finch_size(_active_28775, 1), ))
                        (___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_alt_28778, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_new_prev_28814, _D_prev_28774, _D_prev_28810, _active_28775, D, G, ) = kernel_8cbaf646f1924db3ac9cf03ef2d0d414(_active_28775, ___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_new_prev_28814, _D_prev_28774, _D_prev_28810, D, G, __active_28775_alt_28778, finch_size(_active_28775, 0), finch_size(_active_28775, 1))
                    end
                else
                    __active_28775_in_dense_28781 = glam_release!(__active_28775_in_dense_28781, glam_args)
                    __active_28775_alt_28778 = glam_release!(__active_28775_alt_28778, glam_args)
                    __active_28775_alt_28778 = glam_acquire(glam_alloc_4, GLAM_POOL_4, (finch_size(_D_prev_28774, 0), finch_size(_D_prev_28774, 1), ))
                    (___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_alt_28778, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_to_sparse_28783, _D_new_prev_28814, _D_prev_28774, _D_prev_28810, _active_28775, D, G, ) = kernel_9dcf66ab205f43d9b45f001f6cda3b26(_D_prev_28774, D, ___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_to_sparse_28783, _D_new_prev_28814, _D_prev_28810, _active_28775, G, __active_28775_alt_28778, finch_size(_D_prev_28774, 0), finch_size(_D_prev_28774, 1))
                    __active_28775_stored_28785 = glam_dimension_size(__active_28775_alt_28778, 1)
                    __active_28775_use_dense_28782 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_alt_28778, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_new_prev_28814, _D_prev_28774, _D_prev_28810, _active_28775, D, G, ) = kernel_509b11fe5c034c15a2d17133f0563d03(__active_28775_stored_28785, __active_28775_alt_28778, ___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_to_sparse_28783, _D_new_prev_28814, _D_prev_28774, _D_prev_28810, _active_28775, D, G, __active_28775_use_dense_28782)
                    if __active_28775_use_dense_28782[]
                        _active_28775 = glam_release!(_active_28775, glam_args)
                        _active_28775 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_28775_alt_28778, 0), finch_size(__active_28775_alt_28778, 1), ))
                        (___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_alt_28778, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_new_prev_28814, _D_prev_28774, _D_prev_28810, _active_28775, D, G, ) = kernel_07bfa3004aff4d8a9317e04bfa5edc1c(__active_28775_alt_28778, ___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_new_prev_28814, _D_prev_28774, _D_prev_28810, D, G, _active_28775, finch_size(__active_28775_alt_28778, 0), finch_size(__active_28775_alt_28778, 1))
                    end
                end
                __active_28775_in_dense_28781 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_alt_28778, __active_28775_in_dense_28781, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_new_prev_28814, _D_prev_28774, _D_prev_28810, _active_28775, D, G, ) = kernel_e6bec51a27824f01a6735cd89e64c8c6(__active_28775_use_dense_28782, ___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_alt_28778, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_stored_28785, __active_28775_to_sparse_28783, _D_new_prev_28814, _D_prev_28774, _D_prev_28810, _active_28775, D, G, __active_28775_in_dense_28781)
                if __active_28775_use_dense_28782[]
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_28775, 0), finch_size(G, 1), ))
                    (___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_alt_28778, __active_28775_in_dense_28781, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_new_prev_28814, _D_prev_28774, _D_prev_28810, _active_28775, D, D_new, G, ) = kernel_30e448eb2fa74d3fbfdbd6b60e2d2beb(_active_28775, D, _D_prev_28774, G, ___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_alt_28778, __active_28775_in_dense_28781, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_new_prev_28814, _D_prev_28810, D_new, finch_size(_active_28775, 0), finch_size(_active_28775, 1), finch_size(G, 1))
                else
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_28775_alt_28778, 0), finch_size(G, 1), ))
                    (___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_alt_28778, __active_28775_in_dense_28781, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_new_prev_28814, _D_prev_28774, _D_prev_28810, _active_28775, D, D_new, G, ) = kernel_55924521dc58464eb208d242a7e28805(__active_28775_alt_28778, D, _D_prev_28774, G, ___active_28775_alt_28778_prev_28788, ___active_28775_in_dense_28781_prev_28792, ___active_28775_nnz_28784_prev_28794, ___active_28775_stored_28785_prev_28796, ___active_28775_to_sparse_28783_prev_28798, ___active_28775_use_dense_28782_prev_28800, __D_prev_28774_prev_28802, __active_28775_in_dense_28781, __active_28775_nnz_28784, __active_28775_prev_28806, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_new_prev_28814, _D_prev_28810, _active_28775, D_new, finch_size(__active_28775_alt_28778, 0), finch_size(__active_28775_alt_28778, 1), finch_size(G, 1))
                end
                ___active_28775_alt_28778_changed_28791 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_28775_in_dense_28781_changed_28793 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_28775_nnz_28784_changed_28795 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_28775_stored_28785_changed_28797 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_28775_to_sparse_28783_changed_28799 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_28775_use_dense_28782_changed_28801 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __D_prev_28774_changed_28805 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_28775_changed_28809 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_changed_28813 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_new_changed_28817 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _changed_28787 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_28775_alt_28778, __active_28775_in_dense_28781, __active_28775_nnz_28784, __active_28775_stored_28785, __active_28775_to_sparse_28783, __active_28775_use_dense_28782, _D_prev_28774, _active_28775, _changed_28787, D, D_new, G, ) = kernel_b41b4ff147e248c984e9bb53d6025713(D, D_new, __active_28775_alt_28778, ___active_28775_alt_28778_prev_28788, __active_28775_in_dense_28781, ___active_28775_in_dense_28781_prev_28792, __active_28775_nnz_28784, ___active_28775_nnz_28784_prev_28794, __active_28775_stored_28785, ___active_28775_stored_28785_prev_28796, __active_28775_to_sparse_28783, ___active_28775_to_sparse_28783_prev_28798, __active_28775_use_dense_28782, ___active_28775_use_dense_28782_prev_28800, _D_prev_28774, __D_prev_28774_prev_28802, _active_28775, __active_28775_prev_28806, _D_prev_28810, _D_new_prev_28814, G, ___active_28775_alt_28778_changed_28791, ___active_28775_in_dense_28781_changed_28793, ___active_28775_nnz_28784_changed_28795, ___active_28775_stored_28785_changed_28797, ___active_28775_to_sparse_28783_changed_28799, ___active_28775_use_dense_28782_changed_28801, __D_prev_28774_changed_28805, __active_28775_changed_28809, _D_changed_28813, _D_new_changed_28817, _changed_28787, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(__active_28775_alt_28778, 0), finch_size(__active_28775_alt_28778, 1), finch_size(_D_prev_28774, 0), finch_size(_D_prev_28774, 1), finch_size(_active_28775, 0), finch_size(_active_28775, 1))
                ___active_28775_alt_28778_changed_28791 = glam_release!(___active_28775_alt_28778_changed_28791, glam_args)
                ___active_28775_alt_28778_prev_28788 = glam_release!(___active_28775_alt_28778_prev_28788, glam_args)
                ___active_28775_in_dense_28781_changed_28793 = glam_release!(___active_28775_in_dense_28781_changed_28793, glam_args)
                ___active_28775_in_dense_28781_prev_28792 = glam_release!(___active_28775_in_dense_28781_prev_28792, glam_args)
                ___active_28775_nnz_28784_changed_28795 = glam_release!(___active_28775_nnz_28784_changed_28795, glam_args)
                ___active_28775_nnz_28784_prev_28794 = glam_release!(___active_28775_nnz_28784_prev_28794, glam_args)
                ___active_28775_stored_28785_changed_28797 = glam_release!(___active_28775_stored_28785_changed_28797, glam_args)
                ___active_28775_stored_28785_prev_28796 = glam_release!(___active_28775_stored_28785_prev_28796, glam_args)
                ___active_28775_to_sparse_28783_changed_28799 = glam_release!(___active_28775_to_sparse_28783_changed_28799, glam_args)
                ___active_28775_to_sparse_28783_prev_28798 = glam_release!(___active_28775_to_sparse_28783_prev_28798, glam_args)
                ___active_28775_use_dense_28782_changed_28801 = glam_release!(___active_28775_use_dense_28782_changed_28801, glam_args)
                ___active_28775_use_dense_28782_prev_28800 = glam_release!(___active_28775_use_dense_28782_prev_28800, glam_args)
                __D_prev_28774_changed_28805 = glam_release!(__D_prev_28774_changed_28805, glam_args)
                __D_prev_28774_prev_28802 = glam_release!(__D_prev_28774_prev_28802, glam_args)
                __active_28775_changed_28809 = glam_release!(__active_28775_changed_28809, glam_args)
                __active_28775_prev_28806 = glam_release!(__active_28775_prev_28806, glam_args)
                _D_changed_28813 = glam_release!(_D_changed_28813, glam_args)
                _D_new_changed_28817 = glam_release!(_D_new_changed_28817, glam_args)
                _D_new_prev_28814 = glam_release!(_D_new_prev_28814, glam_args)
                _D_prev_28810 = glam_release!(_D_prev_28810, glam_args)
            end
            _changed_28787 = glam_release!(_changed_28787, glam_args)
            break
        end
        _changed_28818 = glam_release!(_changed_28818, glam_args)
        __active_28775_in_alt_28786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_28775_in_alt_28786, D, ) = kernel_80a33f77497f4905aa0084438f459442(__active_28775_in_dense_28781, D, __active_28775_in_alt_28786)
        __active_28775_alt_28778 = glam_release!(__active_28775_alt_28778, glam_args)
        __active_28775_in_dense_28781 = glam_release!(__active_28775_in_dense_28781, glam_args)
        _D_prev_28774 = glam_release!(_D_prev_28774, glam_args)
        _active_28775 = glam_release!(_active_28775, glam_args)
        D_new = glam_release!(D_new, glam_args)
        if __active_28775_in_alt_28786[]
            __active_28775_in_alt_28786 = glam_release!(__active_28775_in_alt_28786, glam_args)
        else
            __active_28775_in_alt_28786 = glam_release!(__active_28775_in_alt_28786, glam_args)
        end
        break
    end
    _changed_28841 = glam_release!(_changed_28841, glam_args)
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
