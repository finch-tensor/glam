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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#34978 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#34871_alt#34874_stored#34890, ##active#34871_nnz#34880, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, #changed#34978, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_c0c9fe259056418aa3794895013601f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= Inf
        for v21 = 1:v15
            for v22 = 1:v16
                v13[v22,v21] <<Finch.initwrite(Inf)>>= ifelse(v0[v22,v21],0.0,Inf)
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= true
        return v1,v2,v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v13,v12
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#34872 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#34873 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###active#34871_alt#34874_stored#34890, ##active#34871_nnz#34880, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, #D_prev#34870, #init_arg#34872, #init_arg#34873, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_f53e9436be7a4eb7ba0d7d34987c1907(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= Inf
        for v22 = 1:v16
            for v23 = 1:v17
                v13[v23,v22] <<Finch.initwrite(Inf)>>= v0[v23,v22]
            end
        end
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        v15 .= 0
        v15[] <<Finch.initwrite(0)>>= finch_size(v0,1)
        return v1,v2,v3,v4,v5,v13,v14,v15,v6,v7,v8,v9,v10,v11,v0,v12
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#34875 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#34876 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###active#34871_alt#34874_stored#34890, ##active#34871_nnz#34880, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, #D_prev#34870, #init_arg#34875, #init_arg#34876, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = 1
        v19 = 1
        v21 = 1
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_ca72212ec16e4708b7c251fd9556d521(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v26,v27)
        v15 .= Inf
        for v28 = 1:v18
            for v29 = 1:v19
                if !isequal(v0[v29,v28],Inf)
                    for v30 = 1:v21
                        v15[v30,v28] <<min>>= (v0[v29,v28] + v1[v30,v29])
                    end
                end
            end
        end
        for v31 = 1:v26
            for v32 = 1:v27
                v0[v32,v31] <<min>>= v15[v32,v31]
            end
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        v17 .= 0
        v17[] <<Finch.initwrite(0)>>= finch_size(v2,1)
        return v3,v4,v5,v6,v7,v8,v16,v17,v9,v10,v11,v12,v13,v14,v0,v1
    end
end)

# block kernel 3
# arguments: ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_in_dense#34877 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#34941 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#34871_alt#34874_stored#34890, ##active#34871_alt#34874, ##active#34871_in_dense#34877, ##active#34871_nnz#34880, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, #D_prev#34870, #changed#34941, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1949949f77f54acb98591f43ad46e872(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= true
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v15,v2,v3,v4,v5,v6,v16,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 4
# arguments: #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_in_dense#34877 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ###active#34871_alt#34874_stored#34890, ##active#34871_alt#34874, ##active#34871_in_dense#34877, ##active#34871_nnz#34880, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, #D_prev#34870, #active#34871, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = 1
        v19 = 1
        v23 = 1
        v26 = 1
        v27 = 1
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_0357cb61cfd446deb4b077c5ef36a345(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v23,v26,v27,v28,v29)
        v16 .= Inf
        for v30 = 1:v18
            for v31 = 1:v19
                v16[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v31,v30],v1[v31,v30]),v1[v31,v30],Inf)
            end
        end
        for v32 = 1:v26
            for v33 = 1:v27
                if !isequal(v16[v33,v32],Inf)
                    v0[v33,v32] := v1[v33,v32]
                end
            end
        end
        v17 .= Inf
        for v34 = 1:v26
            for v35 = 1:v27
                if !isequal(v16[v35,v34],Inf)
                    for v36 = 1:v23
                        v17[v36,v34] <<min>>= (v16[v35,v34] + v2[v36,v35])
                    end
                end
            end
        end
        for v37 = 1:v28
            for v38 = 1:v29
                v1[v38,v37] <<min>>= v17[v38,v37]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v16,v10,v11,v12,v13,v14,v15,v1,v17,v2
    end
end)

# block kernel 5
# arguments: ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_in_dense#34877 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#34896 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#34871_alt#34874_stored#34890, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_in_dense#34877, ##active#34871_nnz#34880, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, #D_prev#34870, #G_T#34883, #G_stored#34885, #active#34871, #changed#34896, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_09c05bd524e34c50a2ea7b9336235f2b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v22,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 6
# arguments: ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_in_dense#34877 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#34871_alt#34874_stored#34890_prev#34897, ###active#34871_alt#34874_prev#34899, ###active#34871_alt#34874_stored#34890, ###active#34871_in_dense#34877_prev#34903, ###active#34871_nnz#34880_prev#34905, ###active#34871_stored#34881_prev#34907, ###active#34871_to_sparse#34879_prev#34909, ###active#34871_use_dense#34878_prev#34911, ##D_prev#34870_prev#34913, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_in_dense#34877, ##active#34871_nnz#34880, ##active#34871_prev#34917, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##push_pull_condition#34888_prev#34921, ##push_pull_condition#34895_prev#34923, ##push_pull_cost#34886_prev#34925, ##push_pull_cost#34887_prev#34927, ##push_pull_cost#34893_prev#34929, ##push_pull_cost#34894_prev#34931, #D_new_prev#34937, #D_prev#34870, #D_prev#34933, #G_T#34883, #G_stored#34885, #active#34871, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v39 = 1
        v40 = 1
        v41 = 1
        v42 = 1
        v43 = 1
        v44 = 1
        v45 = 1
        v46 = 1
        v47 = 1
        v48 = 1
    Finch.@finch_kernel function kernel_830b595db64b4973886b4232cfcc2955(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43,v44,v45,v46,v47,v48)
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= v0[]
        v23 .= Inf
        for v63 = 1:v39
            for v64 = 1:v40
                if !isequal(v1[v64,v63],Inf)
                    v23[v64,v63] <<Finch.initwrite(Inf)>>= v1[v64,v63]
                end
            end
        end
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= v2[]
        v25 .= 0
        v25[] <<Finch.initwrite(0)>>= v3[]
        v26 .= 0.0
        v26[] <<Finch.initwrite(0.0)>>= v4[]
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= v5[]
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= v6[]
        v29 .= Inf
        for v65 = 1:v41
            for v66 = 1:v42
                v29[v66,v65] <<Finch.initwrite(Inf)>>= v7[v66,v65]
            end
        end
        v30 .= Inf
        for v67 = 1:v43
            for v68 = 1:v44
                v30[v68,v67] <<Finch.initwrite(Inf)>>= v8[v68,v67]
            end
        end
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= v9[]
        v32 .= false
        v32[] <<Finch.initwrite(false)>>= v10[]
        v33 .= 0.0
        v33[] <<Finch.initwrite(0.0)>>= v11[]
        v34 .= 0.0
        v34[] <<Finch.initwrite(0.0)>>= v12[]
        v35 .= 0.0
        v35[] <<Finch.initwrite(0.0)>>= v13[]
        v36 .= 0.0
        v36[] <<Finch.initwrite(0.0)>>= v14[]
        v37 .= Inf
        for v69 = 1:v45
            for v70 = 1:v46
                v37[v70,v69] <<Finch.initwrite(Inf)>>= v15[v70,v69]
            end
        end
        v38 .= Inf
        for v71 = 1:v47
            for v72 = 1:v48
                v38[v72,v71] <<Finch.initwrite(Inf)>>= v16[v72,v71]
            end
        end
        return v22,v23,v0,v24,v25,v26,v27,v28,v29,v17,v18,v1,v2,v3,v30,v4,v5,v31,v32,v33,v34,v35,v36,v38,v7,v37,v19,v20,v8,v9,v10,v11,v12,v13,v14,v15,v21
    end
end)

# block kernel 7
# arguments: #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#34871_alt#34874_stored#34890_prev#34897, ###active#34871_alt#34874_prev#34899, ###active#34871_alt#34874_stored#34890, ###active#34871_in_dense#34877_prev#34903, ###active#34871_nnz#34880_prev#34905, ###active#34871_stored#34881_prev#34907, ###active#34871_to_sparse#34879_prev#34909, ###active#34871_use_dense#34878_prev#34911, ##D_prev#34870_prev#34913, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_nnz#34880, ##active#34871_prev#34917, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, ##push_pull_condition#34888_prev#34921, ##push_pull_condition#34895_prev#34923, ##push_pull_cost#34886_prev#34925, ##push_pull_cost#34887_prev#34927, ##push_pull_cost#34893_prev#34929, ##push_pull_cost#34894_prev#34931, #D_new_prev#34937, #D_prev#34870, #D_prev#34933, #G_T#34883, #G_stored#34885, #active#34871, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v36 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v37 = 1
        v38 = 1
        v57 = 1
        v58 = 1
    Finch.@finch_kernel function kernel_7142e9756fa344148e512bd9ac2838de(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v57,v58)
        v33 .= Inf
        for v59 = 1:v37
            for v60 = 1:v38
                v33[v60,v59] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v60,v59],v1[v60,v59]),v1[v60,v59],Inf)
            end
        end
        v34 .= 0
        for v61 = 1:v57
            for v62 = 1:v58
                v34[] += !isequal(v33[v62,v61],Inf)
            end
        end
        v35 .= false
        v35[] <<Finch.initwrite(false)>>= (v34[] > (0.1 * (finch_size(v33,0) * finch_size(v33,1))))
        v36 .= false
        v36[] <<Finch.initwrite(false)>>= !(v35[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v34,v14,v15,v36,v35,v16,v17,v18,v19,v20,v21,v22,v0,v23,v24,v25,v33,v26,v27,v28,v29,v30,v31,v1,v32
    end
end)

# block kernel 8
# arguments: #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#34871_alt#34874_stored#34890_prev#34897, ###active#34871_alt#34874_prev#34899, ###active#34871_alt#34874_stored#34890, ###active#34871_in_dense#34877_prev#34903, ###active#34871_nnz#34880_prev#34905, ###active#34871_stored#34881_prev#34907, ###active#34871_to_sparse#34879_prev#34909, ###active#34871_use_dense#34878_prev#34911, ##D_prev#34870_prev#34913, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_nnz#34880, ##active#34871_prev#34917, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, ##push_pull_condition#34888_prev#34921, ##push_pull_condition#34895_prev#34923, ##push_pull_cost#34886_prev#34925, ##push_pull_cost#34887_prev#34927, ##push_pull_cost#34893_prev#34929, ##push_pull_cost#34894_prev#34931, #D_new_prev#34937, #D_prev#34870, #D_prev#34933, #G_T#34883, #G_stored#34885, #active#34871, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_2d34f509f1934f199b925782c8bf88d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38)
        v36 .= Inf
        for v59 = 1:v37
            for v60 = 1:v38
                if !isequal(v0[v60,v59],Inf)
                    v36[v60,v59] <<Finch.initwrite(Inf)>>= v0[v60,v59]
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v36,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v0,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 9
# arguments: #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#34871_alt#34874_stored#34890_prev#34897, ###active#34871_alt#34874_prev#34899, ###active#34871_alt#34874_stored#34890, ###active#34871_in_dense#34877_prev#34903, ###active#34871_nnz#34880_prev#34905, ###active#34871_stored#34881_prev#34907, ###active#34871_to_sparse#34879_prev#34909, ###active#34871_use_dense#34878_prev#34911, ##D_prev#34870_prev#34913, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_nnz#34880, ##active#34871_prev#34917, ##active#34871_to_sparse#34879, ##push_pull_condition#34888_prev#34921, ##push_pull_condition#34895_prev#34923, ##push_pull_cost#34886_prev#34925, ##push_pull_cost#34887_prev#34927, ##push_pull_cost#34893_prev#34929, ##push_pull_cost#34894_prev#34931, #D_new_prev#34937, #D_prev#34870, #D_prev#34933, #G_T#34883, #G_stored#34885, #active#34871, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = 1
        v36 = 1
    Finch.@finch_kernel function kernel_b8ef1a1876174e9ab387aa6240af4db6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36)
        v34 .= Inf
        for v57 = 1:v35
            for v58 = 1:v36
                if !isequal(ifelse(!isequal(v0[v58,v57],v1[v58,v57]),v1[v58,v57],Inf),Inf)
                    v34[v58,v57] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v58,v57],v1[v58,v57]),v1[v58,v57],Inf)
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v0,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v1,v33
    end
end)

# block kernel 10
# arguments: ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#34871_alt#34874_stored#34890_prev#34897, ###active#34871_alt#34874_prev#34899, ###active#34871_alt#34874_stored#34890, ###active#34871_in_dense#34877_prev#34903, ###active#34871_nnz#34880_prev#34905, ###active#34871_stored#34881_prev#34907, ###active#34871_to_sparse#34879_prev#34909, ###active#34871_use_dense#34878_prev#34911, ##D_prev#34870_prev#34913, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_nnz#34880, ##active#34871_prev#34917, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, ##push_pull_condition#34888_prev#34921, ##push_pull_condition#34895_prev#34923, ##push_pull_cost#34886_prev#34925, ##push_pull_cost#34887_prev#34927, ##push_pull_cost#34893_prev#34929, ##push_pull_cost#34894_prev#34931, #D_new_prev#34937, #D_prev#34870, #D_prev#34933, #G_T#34883, #G_stored#34885, #active#34871, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_63ccb3081fe947fa8733f8efe57f82f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36)
        v36 .= false
        v36[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,1)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v13,v14,v0,v15,v36,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 11
# arguments: ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#34871_alt#34874_stored#34890_prev#34897, ###active#34871_alt#34874_prev#34899, ###active#34871_alt#34874_stored#34890, ###active#34871_in_dense#34877_prev#34903, ###active#34871_nnz#34880_prev#34905, ###active#34871_stored#34881_prev#34907, ###active#34871_to_sparse#34879_prev#34909, ###active#34871_use_dense#34878_prev#34911, ##D_prev#34870_prev#34913, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_nnz#34880, ##active#34871_prev#34917, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, ##push_pull_condition#34888_prev#34921, ##push_pull_condition#34895_prev#34923, ##push_pull_cost#34886_prev#34925, ##push_pull_cost#34887_prev#34927, ##push_pull_cost#34893_prev#34929, ##push_pull_cost#34894_prev#34931, #D_new_prev#34937, #D_prev#34870, #D_prev#34933, #G_T#34883, #G_stored#34885, #active#34871, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_16b0a843307f4882b99b72d3a4e57183(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38)
        v36 .= Inf
        for v59 = 1:v37
            for v60 = 1:v38
                v36[v60,v59] <<Finch.initwrite(Inf)>>= v0[v60,v59]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v36,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 12
# arguments: ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_in_dense#34877 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#34871_alt#34874_stored#34890_prev#34897, ###active#34871_alt#34874_prev#34899, ###active#34871_alt#34874_stored#34890, ###active#34871_in_dense#34877_prev#34903, ###active#34871_nnz#34880_prev#34905, ###active#34871_stored#34881_prev#34907, ###active#34871_to_sparse#34879_prev#34909, ###active#34871_use_dense#34878_prev#34911, ##D_prev#34870_prev#34913, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_in_dense#34877, ##active#34871_nnz#34880, ##active#34871_prev#34917, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, ##push_pull_condition#34888_prev#34921, ##push_pull_condition#34895_prev#34923, ##push_pull_cost#34886_prev#34925, ##push_pull_cost#34887_prev#34927, ##push_pull_cost#34893_prev#34929, ##push_pull_cost#34894_prev#34931, #D_new_prev#34937, #D_prev#34870, #D_prev#34933, #G_T#34883, #G_stored#34885, #active#34871, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8844c5df35b143d4a7b0e037cdc4fe8b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v37 .= false
        v37[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v37,v13,v14,v15,v16,v0,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36
    end
end)

# block kernel 13
# arguments: #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_in_dense#34877 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#34871_alt#34874_stored#34890_prev#34897, ###active#34871_alt#34874_prev#34899, ###active#34871_alt#34874_stored#34890, ###active#34871_in_dense#34877_prev#34903, ###active#34871_nnz#34880_prev#34905, ###active#34871_stored#34881_prev#34907, ###active#34871_to_sparse#34879_prev#34909, ###active#34871_use_dense#34878_prev#34911, ##D_prev#34870_prev#34913, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_in_dense#34877, ##active#34871_nnz#34880, ##active#34871_prev#34917, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, ##push_pull_condition#34888_prev#34921, ##push_pull_condition#34895_prev#34923, ##push_pull_cost#34886_prev#34925, ##push_pull_cost#34887_prev#34927, ##push_pull_cost#34893_prev#34929, ##push_pull_cost#34894_prev#34931, #D_new_prev#34937, #D_prev#34870, #D_prev#34933, #G_T#34883, #G_stored#34885, #active#34871, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_3e545afd08ab41ab86ea33a74b160d1c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
        for v60 = 1:v38
            for v61 = 1:v39
                if !isequal(v0[v61,v60],Inf)
                    v2[v61,v60] := v1[v61,v60]
                end
            end
        end
        v35 .= 0.0
        v35[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v3,0),1)) * max(min(finch_size(v0,1),v4[]),1))
        v36 .= 0.0
        v36[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(finch_size(v0,1),finch_size(v5,0)),1)) * max(v6[],1))
        v37 .= false
        v37[] <<Finch.initwrite(false)>>= (v35[] <= v36[])
        return v7,v8,v9,v10,v11,v12,v13,v14,v15,v4,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v2,v31,v3,v6,v0,v37,v32,v35,v36,v33,v34,v1,v5
    end
end)

# block kernel 14
# arguments: #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_in_dense#34877 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#36349 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ####active#34871_alt#34874_stored#34890_prev#34897, ###active#34871_alt#34874_prev#34899, ###active#34871_alt#34874_stored#34890, ###active#34871_in_dense#34877_prev#34903, ###active#34871_nnz#34880_prev#34905, ###active#34871_stored#34881_prev#34907, ###active#34871_to_sparse#34879_prev#34909, ###active#34871_use_dense#34878_prev#34911, ##D_prev#34870_prev#34913, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_in_dense#34877, ##active#34871_nnz#34880, ##active#34871_prev#34917, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, ##push_pull_condition#34888_prev#34921, ##push_pull_condition#34895_prev#34923, ##push_pull_cost#34886_prev#34925, ##push_pull_cost#34887_prev#34927, ##push_pull_cost#34893_prev#34929, ##push_pull_cost#34894_prev#34931, #D_new_prev#34937, #D_prev#34870, #D_prev#34933, #G_T#34883, #G_stored#34885, #active#34871, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v39 = Finch.ShortCircuitScalar{Inf, Float64}()
        v40 = 1
        v41 = 1
        v42 = 1
    Finch.@finch_kernel function kernel_4911b8d40f004239843d13a535324857(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42)
        v38 .= Inf
        for v64 = 1:v40
            for v65 = 1:v42
                v39 .= Inf
                for v66 = 1:v41
                    v39[] <<min>>= (v0[v66,v64] + v1[v66,v65])
                end
                v38[v65,v64] <<min>>= v39[]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v1,v29,v0,v30,v31,v32,v33,v34,v35,v36,v38,v37
    end
end)

# block kernel 15
# arguments: #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_in_dense#34877 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#34871_alt#34874_stored#34890_prev#34897, ###active#34871_alt#34874_prev#34899, ###active#34871_alt#34874_stored#34890, ###active#34871_in_dense#34877_prev#34903, ###active#34871_nnz#34880_prev#34905, ###active#34871_stored#34881_prev#34907, ###active#34871_to_sparse#34879_prev#34909, ###active#34871_use_dense#34878_prev#34911, ##D_prev#34870_prev#34913, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_in_dense#34877, ##active#34871_nnz#34880, ##active#34871_prev#34917, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, ##push_pull_condition#34888_prev#34921, ##push_pull_condition#34895_prev#34923, ##push_pull_cost#34886_prev#34925, ##push_pull_cost#34887_prev#34927, ##push_pull_cost#34893_prev#34929, ##push_pull_cost#34894_prev#34931, #D_new_prev#34937, #D_prev#34870, #D_prev#34933, #G_T#34883, #G_stored#34885, #active#34871, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v39 = 1
        v40 = 1
        v42 = 1
    Finch.@finch_kernel function kernel_e8dfd445c9a645b3b6621e10563cd2fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v42)
        v38 .= Inf
        for v63 = 1:v39
            for v64 = 1:v40
                if !isequal(v0[v64,v63],Inf)
                    for v65 = 1:v42
                        v38[v65,v63] <<min>>= (v0[v64,v63] + v1[v65,v64])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v0,v31,v32,v33,v34,v35,v36,v37,v38,v1
    end
end)

# block kernel 16
# arguments: ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_in_dense#34877 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#34871_alt#34874_stored#34890_prev#34897, ###active#34871_alt#34874_prev#34899, ###active#34871_in_dense#34877_prev#34903, ###active#34871_nnz#34880_prev#34905, ###active#34871_stored#34881_prev#34907, ###active#34871_to_sparse#34879_prev#34909, ###active#34871_use_dense#34878_prev#34911, ##D_prev#34870_prev#34913, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_in_dense#34877, ##active#34871_nnz#34880, ##active#34871_prev#34917, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, ##push_pull_condition#34888_prev#34921, ##push_pull_condition#34895_prev#34923, ##push_pull_cost#34886_prev#34925, ##push_pull_cost#34887_prev#34927, ##push_pull_cost#34893_prev#34929, ##push_pull_cost#34894_prev#34931, #D_new_prev#34937, #D_prev#34870, #D_prev#34933, #G_T#34883, #G_stored#34885, #active#34871, #push_pull_condition#34888, #push_pull_cost#34886, #push_pull_cost#34887, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v34 = 1
        v35 = 1
    Finch.@finch_kernel function kernel_7573c24b89df444eb33f2347204e731c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        for v56 = 1:v34
            for v57 = 1:v35
                if !isequal(v0[v57,v56],Inf)
                    v2[v57,v56] := v1[v57,v56]
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v2,v26,v27,v28,v29,v30,v31,v32,v1,v33
    end
end)

# block kernel 17
# arguments: ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_in_dense#34877 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#34871_alt#34874_stored#34890_prev#34897, ###active#34871_alt#34874_prev#34899, ###active#34871_alt#34874_stored#34890, ###active#34871_in_dense#34877_prev#34903, ###active#34871_nnz#34880_prev#34905, ###active#34871_stored#34881_prev#34907, ###active#34871_to_sparse#34879_prev#34909, ###active#34871_use_dense#34878_prev#34911, ##D_prev#34870_prev#34913, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_in_dense#34877, ##active#34871_nnz#34880, ##active#34871_prev#34917, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, ##push_pull_condition#34888_prev#34921, ##push_pull_condition#34895_prev#34923, ##push_pull_cost#34886_prev#34925, ##push_pull_cost#34887_prev#34927, ##push_pull_cost#34893_prev#34929, ##push_pull_cost#34894_prev#34931, #D_new_prev#34937, #D_prev#34870, #D_prev#34933, #G_T#34883, #G_stored#34885, #active#34871, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ca785cc2f2f4416495b499b5fd6d5bc8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v35 .= 0.0
        v35[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(finch_size(v1,0),1)) * max(min(v2[],v3[]),1))
        v36 .= 0.0
        v36[] <<Finch.initwrite(0.0)>>= ((max(finch_size(v0,0),1) * max(min(v2[],finch_size(v4,0)),1)) * max(v5[],1))
        v37 .= false
        v37[] <<Finch.initwrite(false)>>= (v35[] <= v36[])
        return v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v3,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v1,v5,v30,v31,v37,v32,v33,v35,v36,v34,v4
    end
end)

# block kernel 18
# arguments: ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_in_dense#34877 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #short_circuit#36660 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ####active#34871_alt#34874_stored#34890_prev#34897, ###active#34871_alt#34874_prev#34899, ###active#34871_alt#34874_stored#34890, ###active#34871_in_dense#34877_prev#34903, ###active#34871_nnz#34880_prev#34905, ###active#34871_stored#34881_prev#34907, ###active#34871_to_sparse#34879_prev#34909, ###active#34871_use_dense#34878_prev#34911, ##D_prev#34870_prev#34913, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_in_dense#34877, ##active#34871_nnz#34880, ##active#34871_prev#34917, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, ##push_pull_condition#34888_prev#34921, ##push_pull_condition#34895_prev#34923, ##push_pull_cost#34886_prev#34925, ##push_pull_cost#34887_prev#34927, ##push_pull_cost#34893_prev#34929, ##push_pull_cost#34894_prev#34931, #D_new_prev#34937, #D_prev#34870, #D_prev#34933, #G_T#34883, #G_stored#34885, #active#34871, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v39 = Finch.ShortCircuitScalar{Inf, Float64}()
        v40 = 1
        v41 = 1
        v42 = 1
    Finch.@finch_kernel function kernel_c7e709fd32cb4e1d9000e6035c1a4c80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42)
        v38 .= Inf
        for v64 = 1:v40
            for v65 = 1:v42
                v39 .= Inf
                for v66 = 1:v41
                    v39[] <<min>>= (v0[Finch.follow(v66),v64] + v1[v66,v65])
                end
                v38[v65,v64] <<min>>= v39[]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v1,v28,v29,v30,v31,v32,v33,v34,v35,v36,v38,v37
    end
end)

# block kernel 19
# arguments: ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_in_dense#34877 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#34871_alt#34874_stored#34890_prev#34897, ###active#34871_alt#34874_prev#34899, ###active#34871_alt#34874_stored#34890, ###active#34871_in_dense#34877_prev#34903, ###active#34871_nnz#34880_prev#34905, ###active#34871_stored#34881_prev#34907, ###active#34871_to_sparse#34879_prev#34909, ###active#34871_use_dense#34878_prev#34911, ##D_prev#34870_prev#34913, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_in_dense#34877, ##active#34871_nnz#34880, ##active#34871_prev#34917, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, ##push_pull_condition#34888_prev#34921, ##push_pull_condition#34895_prev#34923, ##push_pull_cost#34886_prev#34925, ##push_pull_cost#34887_prev#34927, ##push_pull_cost#34893_prev#34929, ##push_pull_cost#34894_prev#34931, #D_new_prev#34937, #D_prev#34870, #D_prev#34933, #G_T#34883, #G_stored#34885, #active#34871, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v39 = 1
        v40 = 1
        v42 = 1
    Finch.@finch_kernel function kernel_959bf527fed2475a9bc4d4268c7f923f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v42)
        v38 .= Inf
        for v63 = 1:v39
            for v64 = 1:v40
                if !isequal(v0[v64,v63],Inf)
                    for v65 = 1:v42
                        v38[v65,v63] <<min>>= (v0[v64,v63] + v1[v65,v64])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v1
    end
end)

# block kernel 20
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_stored#34890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ####active#34871_alt#34874_stored#34890_prev#34897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_alt#34874 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#34871_alt#34874_prev#34899 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_in_dense#34877 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_in_dense#34877_prev#34903 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_nnz#34880 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#34871_nnz#34880_prev#34905 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#34871_stored#34881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#34871_stored#34881_prev#34907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#34871_to_sparse#34879 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_to_sparse#34879_prev#34909 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_use_dense#34878 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_prev#34911 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#34870 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_prev#34870_prev#34913 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#34871 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_prev#34917 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #push_pull_condition#34888 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34888_prev#34921 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#34895 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_prev#34923 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#34886 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34886_prev#34925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34887_prev#34927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34893_prev#34929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#34894 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#34894_prev#34931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#34933 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_prev#34937 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_T#34883_stored#34884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#34889_stored#34891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#34883 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#34885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#34871_alt#34874_stored#34890_changed#34898 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_alt#34874_changed#34902 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_in_dense#34877_changed#34904 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_nnz#34880_changed#34906 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_stored#34881_changed#34908 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_to_sparse#34879_changed#34910 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#34871_use_dense#34878_changed#34912 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#34870_changed#34916 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#34871_changed#34920 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34888_changed#34922 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#34895_changed#34924 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34886_changed#34926 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34887_changed#34928 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34893_changed#34930 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#34894_changed#34932 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#34936 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#34940 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#34896 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#34871_alt#34874_stored#34890, ##G_T#34883_stored#34884, ##G_T#34889_stored#34891, ##active#34871_alt#34874, ##active#34871_in_dense#34877, ##active#34871_nnz#34880, ##active#34871_stored#34881, ##active#34871_to_sparse#34879, ##active#34871_use_dense#34878, #D_prev#34870, #G_T#34883, #G_stored#34885, #active#34871, #changed#34896, #push_pull_condition#34888, #push_pull_condition#34895, #push_pull_cost#34886, #push_pull_cost#34887, #push_pull_cost#34893, #push_pull_cost#34894, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v39 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v40 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v41 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v42 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v43 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v44 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v45 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v46 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v47 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v48 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v49 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v50 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v51 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v52 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v53 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v54 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v55 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v56 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v57 = 1
        v58 = 1
        v59 = 1
        v60 = 1
        v61 = 1
        v62 = 1
        v65 = 1
        v66 = 1
        v69 = 1
        v70 = 1
    Finch.@finch_kernel function kernel_ccaa08502f894d4684e5b452626f95b1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43,v44,v45,v46,v47,v48,v49,v50,v51,v52,v53,v54,v55,v56,v57,v58,v59,v60,v61,v62,v65,v66,v69,v70)
        for v81 = 1:v59
            for v82 = 1:v60
                v0[v82,v81] <<min>>= v1[v82,v81]
            end
        end
        v39 .= false
        v39[] <<Finch.initwrite(false)>>= !isequal(v2[],v3[])
        v40 .= false
        for v83 = 1:v61
            for v84 = 1:v62
                v40[] |= !isequal(v4[v84,v83],v5[v84,v83])
            end
        end
        v41 .= false
        v41[] <<Finch.initwrite(false)>>= !isequal(v6[],v7[])
        v42 .= false
        v42[] <<Finch.initwrite(false)>>= !isequal(v8[],v9[])
        v43 .= false
        v43[] <<Finch.initwrite(false)>>= !isequal(v10[],v11[])
        v44 .= false
        v44[] <<Finch.initwrite(false)>>= !isequal(v12[],v13[])
        v45 .= false
        v45[] <<Finch.initwrite(false)>>= !isequal(v14[],v15[])
        v46 .= false
        for v85 = 1:v65
            for v86 = 1:v66
                v46[] |= !isequal(v16[v86,v85],v17[v86,v85])
            end
        end
        v47 .= false
        for v87 = 1:v69
            for v88 = 1:v70
                v47[] |= !isequal(v18[v88,v87],v19[v88,v87])
            end
        end
        v48 .= false
        v48[] <<Finch.initwrite(false)>>= !isequal(v20[],v21[])
        v49 .= false
        v49[] <<Finch.initwrite(false)>>= !isequal(v22[],v23[])
        v50 .= false
        v50[] <<Finch.initwrite(false)>>= !isequal(v24[],v25[])
        v51 .= false
        v51[] <<Finch.initwrite(false)>>= !isequal(v26[],v27[])
        v52 .= false
        v52[] <<Finch.initwrite(false)>>= !isequal(v28[],v29[])
        v53 .= false
        v53[] <<Finch.initwrite(false)>>= !isequal(v30[],v31[])
        v54 .= false
        for v89 = 1:v57
            for v90 = 1:v58
                v54[] |= !isequal(v0[v90,v89],v32[v90,v89])
            end
        end
        v55 .= false
        for v91 = 1:v59
            for v92 = 1:v60
                v55[] |= !isequal(v1[v92,v91],v33[v92,v91])
            end
        end
        v56 .= false
        v56[] <<Finch.initwrite(false)>>= Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(v39[],v40[]),v41[]),v42[]),v43[]),v44[]),v45[]),v46[]),v47[]),v48[]),v49[]),v50[]),v51[]),v52[]),v53[]),v54[]),v55[])
        return v2,v34,v35,v4,v6,v8,v10,v12,v14,v16,v36,v37,v18,v56,v20,v22,v24,v26,v28,v30,v0,v1,v38
    end
end)

# block kernel 21
# arguments: ##active#34871_in_dense#34877 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#34871_in_alt#34882 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#34871_in_alt#34882, D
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
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_sssp(G, S)
    local D, _changed_34978, ___active_34871_alt_34874_stored_34890, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, _D_prev_34870, _init_arg_34872, _init_arg_34873, _active_34871, D_new, _init_arg_34875, _init_arg_34876, __active_34871_alt_34874, __active_34871_in_dense_34877, _changed_34941, _G_T_34883, _G_stored_34885, __G_T_34883_stored_34884, __G_T_34889_stored_34891, _changed_34896, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __active_34871_prev_34917, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_prev_34933, _D_new_prev_34937, _short_circuit_36349, _short_circuit_36660, ____active_34871_alt_34874_stored_34890_changed_34898, ___active_34871_alt_34874_changed_34902, ___active_34871_in_dense_34877_changed_34904, ___active_34871_nnz_34880_changed_34906, ___active_34871_stored_34881_changed_34908, ___active_34871_to_sparse_34879_changed_34910, ___active_34871_use_dense_34878_changed_34912, __D_prev_34870_changed_34916, __active_34871_changed_34920, __push_pull_condition_34888_changed_34922, __push_pull_condition_34895_changed_34924, __push_pull_cost_34886_changed_34926, __push_pull_cost_34887_changed_34928, __push_pull_cost_34893_changed_34930, __push_pull_cost_34894_changed_34932, _D_changed_34936, _D_new_changed_34940, __active_34871_in_alt_34882
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _changed_34978 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (___active_34871_alt_34874_stored_34890, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _changed_34978, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, ) = kernel_c0c9fe259056418aa3794895013601f6(S, ___active_34871_alt_34874_stored_34890, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, G, D, _changed_34978, finch_size(S, 0), finch_size(S, 1))
    while _changed_34978[]
        _changed_34978 = glam_release!(_changed_34978, glam_args)
        _D_prev_34870 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_34872 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_34873 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (___active_34871_alt_34874_stored_34890, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _D_prev_34870, _init_arg_34872, _init_arg_34873, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, ) = kernel_f53e9436be7a4eb7ba0d7d34987c1907(D, ___active_34871_alt_34874_stored_34890, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, G, _D_prev_34870, _init_arg_34872, _init_arg_34873, finch_size(D, 0), finch_size(D, 1))
        _active_34871 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_34872[]) * Int(_init_arg_34873[]))), Int(_init_arg_34873[])), Int(_init_arg_34872[])))
        _init_arg_34872 = glam_release!(_init_arg_34872, glam_args)
        _init_arg_34873 = glam_release!(_init_arg_34873, glam_args)
        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_34875 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_34876 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (___active_34871_alt_34874_stored_34890, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _D_prev_34870, _init_arg_34875, _init_arg_34876, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, ) = kernel_ca72212ec16e4708b7c251fd9556d521(D, G, _active_34871, ___active_34871_alt_34874_stored_34890, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _D_prev_34870, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D_new, _init_arg_34875, _init_arg_34876, finch_size(D, 0), finch_size(D, 1), finch_size(G, 1), finch_size(D_new, 0), finch_size(D_new, 1))
        _active_34871 = glam_release!(_active_34871, glam_args)
        D_new = glam_release!(D_new, glam_args)
        __active_34871_alt_34874 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_34875[]) * Int(_init_arg_34876[]))), Int(_init_arg_34876[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_34875[]) + 1)), zeros(Bool, Int(_init_arg_34875[]) * Int(_init_arg_34876[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_34875[])))
        _init_arg_34875 = glam_release!(_init_arg_34875, glam_args)
        _init_arg_34876 = glam_release!(_init_arg_34876, glam_args)
        __active_34871_in_dense_34877 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _changed_34941 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (___active_34871_alt_34874_stored_34890, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _D_prev_34870, _changed_34941, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, ) = kernel_1949949f77f54acb98591f43ad46e872(___active_34871_alt_34874_stored_34890, __active_34871_alt_34874, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _D_prev_34870, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, __active_34871_in_dense_34877, _changed_34941)
        while _changed_34941[]
            _changed_34941 = glam_release!(_changed_34941, glam_args)
            _active_34871 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_34870, 0), finch_size(_D_prev_34870, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_34870, 0), finch_size(_D_prev_34870, 1), ))
            (___active_34871_alt_34874_stored_34890, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _D_prev_34870, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, D_new, G, ) = kernel_0357cb61cfd446deb4b077c5ef36a345(_D_prev_34870, D, G, ___active_34871_alt_34874_stored_34890, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, _active_34871, D_new, finch_size(_D_prev_34870, 0), finch_size(_D_prev_34870, 1), finch_size(G, 1), finch_size(_active_34871, 0), finch_size(_active_34871, 1), finch_size(D_new, 0), finch_size(D_new, 1))
            _G_T_34883 = glam_transpose(G, (1, 0,))
            _G_stored_34885 = glam_dimension_size(G, 1)
            __G_T_34883_stored_34884 = glam_dimension_size(_G_T_34883, 1)
            __G_T_34889_stored_34891 = glam_dimension_size(_G_T_34883, 1)
            _changed_34896 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (___active_34871_alt_34874_stored_34890, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _D_prev_34870, _G_T_34883, _G_stored_34885, _active_34871, _changed_34896, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, D_new, G, ) = kernel_09c05bd524e34c50a2ea7b9336235f2b(___active_34871_alt_34874_stored_34890, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _D_prev_34870, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, D_new, G, _changed_34896)
            while _changed_34896[]
                _changed_34896 = glam_release!(_changed_34896, glam_args)
                ____active_34871_alt_34874_stored_34890_prev_34897 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                ___active_34871_alt_34874_prev_34899 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_34871_alt_34874, 0), finch_size(__active_34871_alt_34874, 1), ))
                ___active_34871_in_dense_34877_prev_34903 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_34871_nnz_34880_prev_34905 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___active_34871_stored_34881_prev_34907 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                ___active_34871_to_sparse_34879_prev_34909 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_34871_use_dense_34878_prev_34911 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __D_prev_34870_prev_34913 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_34870, 0), finch_size(_D_prev_34870, 1), ))
                __active_34871_prev_34917 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_34871, 0), finch_size(_active_34871, 1), ))
                __push_pull_condition_34888_prev_34921 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_condition_34895_prev_34923 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_cost_34886_prev_34925 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __push_pull_cost_34887_prev_34927 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __push_pull_cost_34893_prev_34929 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __push_pull_cost_34894_prev_34931 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_prev_34933 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_new_prev_34937 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D_new, 0), finch_size(D_new, 1), ))
                (____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, ) = kernel_830b595db64b4973886b4232cfcc2955(___active_34871_alt_34874_stored_34890, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _D_prev_34870, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, D_new, __G_T_34883_stored_34884, __G_T_34889_stored_34891, _G_T_34883, _G_stored_34885, G, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __active_34871_prev_34917, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_prev_34933, _D_new_prev_34937, finch_size(__active_34871_alt_34874, 0), finch_size(__active_34871_alt_34874, 1), finch_size(_D_prev_34870, 0), finch_size(_D_prev_34870, 1), finch_size(_active_34871, 0), finch_size(_active_34871, 1), finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1))
                D_new = glam_release!(D_new, glam_args)
                if __active_34871_in_dense_34877[]
                    __active_34871_in_dense_34877 = glam_release!(__active_34871_in_dense_34877, glam_args)
                    _active_34871 = glam_release!(_active_34871, glam_args)
                    _active_34871 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_34870, 0), finch_size(_D_prev_34870, 1), ))
                    __active_34871_nnz_34880 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_34871_use_dense_34878 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_34871_to_sparse_34879 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, ) = kernel_7142e9756fa344148e512bd9ac2838de(_D_prev_34870, D, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_prev_34917, __active_34871_stored_34881, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34933, _G_T_34883, _G_stored_34885, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, G, _active_34871, __active_34871_nnz_34880, __active_34871_use_dense_34878, __active_34871_to_sparse_34879, finch_size(_D_prev_34870, 0), finch_size(_D_prev_34870, 1), finch_size(_active_34871, 0), finch_size(_active_34871, 1))
                    if __active_34871_to_sparse_34879[]
                        __active_34871_alt_34874 = glam_release!(__active_34871_alt_34874, glam_args)
                        __active_34871_alt_34874 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_34871, 0), finch_size(_active_34871, 1), ))
                        (____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, ) = kernel_2d34f509f1934f199b925782c8bf88d5(_active_34871, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, __active_34871_alt_34874, finch_size(_active_34871, 0), finch_size(_active_34871, 1))
                    end
                else
                    __active_34871_in_dense_34877 = glam_release!(__active_34871_in_dense_34877, glam_args)
                    __active_34871_alt_34874 = glam_release!(__active_34871_alt_34874, glam_args)
                    __active_34871_alt_34874 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_prev_34870, 0), finch_size(_D_prev_34870, 1), ))
                    (____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_to_sparse_34879, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, ) = kernel_b8ef1a1876174e9ab387aa6240af4db6(_D_prev_34870, D, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_to_sparse_34879, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, G, __active_34871_alt_34874, finch_size(_D_prev_34870, 0), finch_size(_D_prev_34870, 1))
                    __active_34871_stored_34881 = glam_dimension_size(__active_34871_alt_34874, 1)
                    __active_34871_use_dense_34878 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, ) = kernel_63ccb3081fe947fa8733f8efe57f82f0(__active_34871_stored_34881, __active_34871_alt_34874, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_to_sparse_34879, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, __active_34871_use_dense_34878)
                    if __active_34871_use_dense_34878[]
                        _active_34871 = glam_release!(_active_34871, glam_args)
                        _active_34871 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_34871_alt_34874, 0), finch_size(__active_34871_alt_34874, 1), ))
                        (____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, ) = kernel_16b0a843307f4882b99b72d3a4e57183(__active_34871_alt_34874, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, _active_34871, finch_size(__active_34871_alt_34874, 0), finch_size(__active_34871_alt_34874, 1))
                    end
                end
                __active_34871_in_dense_34877 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, ) = kernel_8844c5df35b143d4a7b0e037cdc4fe8b(__active_34871_use_dense_34878, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, __active_34871_in_dense_34877)
                if __active_34871_use_dense_34878[]
                    _push_pull_cost_34886 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_34887 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_34888 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, ) = kernel_3e545afd08ab41ab86ea33a74b160d1c(_active_34871, D, _D_prev_34870, _G_T_34883, __G_T_34883_stored_34884, G, _G_stored_34885, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34933, _push_pull_condition_34895, _push_pull_cost_34893, _push_pull_cost_34894, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_condition_34888, finch_size(_active_34871, 0), finch_size(_active_34871, 1))
                    if _push_pull_condition_34888[]
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_34871, 0), finch_size(_G_T_34883, 0), ))
                        _short_circuit_36349 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, D_new, G, ) = kernel_4911b8d40f004239843d13a535324857(_active_34871, _G_T_34883, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_stored_34885, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, D_new, _short_circuit_36349, finch_size(_active_34871, 0), finch_size(_active_34871, 1), finch_size(_G_T_34883, 0))
                        _short_circuit_36349 = glam_release!(_short_circuit_36349, glam_args)
                    else
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_34871, 0), finch_size(G, 1), ))
                        (____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, D_new, G, ) = kernel_e8dfd445c9a645b3b6621e10563cd2fa(_active_34871, G, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, D_new, finch_size(_active_34871, 0), finch_size(_active_34871, 1), finch_size(G, 1))
                    end
                else
                    (____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_cost_34886, _push_pull_cost_34887, D, G, ) = kernel_7573c24b89df444eb33f2347204e731c(__active_34871_alt_34874, D, _D_prev_34870, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_cost_34886, _push_pull_cost_34887, G, finch_size(__active_34871_alt_34874, 0), finch_size(__active_34871_alt_34874, 1))
                    ___active_34871_alt_34874_stored_34890 = glam_dimension_size(__active_34871_alt_34874, 1)
                    _push_pull_cost_34893 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_34894 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_34895 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, ) = kernel_ca785cc2f2f4416495b499b5fd6d5bc8(__active_34871_alt_34874, _G_T_34883, ___active_34871_alt_34874_stored_34890, __G_T_34889_stored_34891, G, _G_stored_34885, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _active_34871, _push_pull_condition_34888, _push_pull_cost_34886, _push_pull_cost_34887, D, _push_pull_cost_34893, _push_pull_cost_34894, _push_pull_condition_34895)
                    if _push_pull_condition_34895[]
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_34871_alt_34874, 0), finch_size(_G_T_34883, 0), ))
                        _short_circuit_36660 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, D_new, G, ) = kernel_c7e709fd32cb4e1d9000e6035c1a4c80(__active_34871_alt_34874, _G_T_34883, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, G, D_new, _short_circuit_36660, finch_size(__active_34871_alt_34874, 0), finch_size(__active_34871_alt_34874, 1), finch_size(_G_T_34883, 0))
                        _short_circuit_36660 = glam_release!(_short_circuit_36660, glam_args)
                    else
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_34871_alt_34874, 0), finch_size(G, 1), ))
                        (____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, D_new, G, ) = kernel_959bf527fed2475a9bc4d4268c7f923f(__active_34871_alt_34874, G, ____active_34871_alt_34874_stored_34890_prev_34897, ___active_34871_alt_34874_prev_34899, ___active_34871_alt_34874_stored_34890, ___active_34871_in_dense_34877_prev_34903, ___active_34871_nnz_34880_prev_34905, ___active_34871_stored_34881_prev_34907, ___active_34871_to_sparse_34879_prev_34909, ___active_34871_use_dense_34878_prev_34911, __D_prev_34870_prev_34913, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_prev_34917, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, __push_pull_condition_34888_prev_34921, __push_pull_condition_34895_prev_34923, __push_pull_cost_34886_prev_34925, __push_pull_cost_34887_prev_34927, __push_pull_cost_34893_prev_34929, __push_pull_cost_34894_prev_34931, _D_new_prev_34937, _D_prev_34870, _D_prev_34933, _G_T_34883, _G_stored_34885, _active_34871, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, D_new, finch_size(__active_34871_alt_34874, 0), finch_size(__active_34871_alt_34874, 1), finch_size(G, 1))
                    end
                end
                ____active_34871_alt_34874_stored_34890_changed_34898 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_34871_alt_34874_changed_34902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_34871_in_dense_34877_changed_34904 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_34871_nnz_34880_changed_34906 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_34871_stored_34881_changed_34908 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_34871_to_sparse_34879_changed_34910 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_34871_use_dense_34878_changed_34912 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __D_prev_34870_changed_34916 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_34871_changed_34920 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_condition_34888_changed_34922 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_condition_34895_changed_34924 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_cost_34886_changed_34926 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_cost_34887_changed_34928 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_cost_34893_changed_34930 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_cost_34894_changed_34932 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_changed_34936 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_new_changed_34940 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _changed_34896 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___active_34871_alt_34874_stored_34890, __G_T_34883_stored_34884, __G_T_34889_stored_34891, __active_34871_alt_34874, __active_34871_in_dense_34877, __active_34871_nnz_34880, __active_34871_stored_34881, __active_34871_to_sparse_34879, __active_34871_use_dense_34878, _D_prev_34870, _G_T_34883, _G_stored_34885, _active_34871, _changed_34896, _push_pull_condition_34888, _push_pull_condition_34895, _push_pull_cost_34886, _push_pull_cost_34887, _push_pull_cost_34893, _push_pull_cost_34894, D, D_new, G, ) = kernel_ccaa08502f894d4684e5b452626f95b1(D, D_new, ___active_34871_alt_34874_stored_34890, ____active_34871_alt_34874_stored_34890_prev_34897, __active_34871_alt_34874, ___active_34871_alt_34874_prev_34899, __active_34871_in_dense_34877, ___active_34871_in_dense_34877_prev_34903, __active_34871_nnz_34880, ___active_34871_nnz_34880_prev_34905, __active_34871_stored_34881, ___active_34871_stored_34881_prev_34907, __active_34871_to_sparse_34879, ___active_34871_to_sparse_34879_prev_34909, __active_34871_use_dense_34878, ___active_34871_use_dense_34878_prev_34911, _D_prev_34870, __D_prev_34870_prev_34913, _active_34871, __active_34871_prev_34917, _push_pull_condition_34888, __push_pull_condition_34888_prev_34921, _push_pull_condition_34895, __push_pull_condition_34895_prev_34923, _push_pull_cost_34886, __push_pull_cost_34886_prev_34925, _push_pull_cost_34887, __push_pull_cost_34887_prev_34927, _push_pull_cost_34893, __push_pull_cost_34893_prev_34929, _push_pull_cost_34894, __push_pull_cost_34894_prev_34931, _D_prev_34933, _D_new_prev_34937, __G_T_34883_stored_34884, __G_T_34889_stored_34891, _G_T_34883, _G_stored_34885, G, ____active_34871_alt_34874_stored_34890_changed_34898, ___active_34871_alt_34874_changed_34902, ___active_34871_in_dense_34877_changed_34904, ___active_34871_nnz_34880_changed_34906, ___active_34871_stored_34881_changed_34908, ___active_34871_to_sparse_34879_changed_34910, ___active_34871_use_dense_34878_changed_34912, __D_prev_34870_changed_34916, __active_34871_changed_34920, __push_pull_condition_34888_changed_34922, __push_pull_condition_34895_changed_34924, __push_pull_cost_34886_changed_34926, __push_pull_cost_34887_changed_34928, __push_pull_cost_34893_changed_34930, __push_pull_cost_34894_changed_34932, _D_changed_34936, _D_new_changed_34940, _changed_34896, finch_size(D, 0), finch_size(D, 1), finch_size(D_new, 0), finch_size(D_new, 1), finch_size(__active_34871_alt_34874, 0), finch_size(__active_34871_alt_34874, 1), finch_size(_D_prev_34870, 0), finch_size(_D_prev_34870, 1), finch_size(_active_34871, 0), finch_size(_active_34871, 1))
                ____active_34871_alt_34874_stored_34890_changed_34898 = glam_release!(____active_34871_alt_34874_stored_34890_changed_34898, glam_args)
                ____active_34871_alt_34874_stored_34890_prev_34897 = glam_release!(____active_34871_alt_34874_stored_34890_prev_34897, glam_args)
                ___active_34871_alt_34874_changed_34902 = glam_release!(___active_34871_alt_34874_changed_34902, glam_args)
                ___active_34871_alt_34874_prev_34899 = glam_release!(___active_34871_alt_34874_prev_34899, glam_args)
                ___active_34871_in_dense_34877_changed_34904 = glam_release!(___active_34871_in_dense_34877_changed_34904, glam_args)
                ___active_34871_in_dense_34877_prev_34903 = glam_release!(___active_34871_in_dense_34877_prev_34903, glam_args)
                ___active_34871_nnz_34880_changed_34906 = glam_release!(___active_34871_nnz_34880_changed_34906, glam_args)
                ___active_34871_nnz_34880_prev_34905 = glam_release!(___active_34871_nnz_34880_prev_34905, glam_args)
                ___active_34871_stored_34881_changed_34908 = glam_release!(___active_34871_stored_34881_changed_34908, glam_args)
                ___active_34871_stored_34881_prev_34907 = glam_release!(___active_34871_stored_34881_prev_34907, glam_args)
                ___active_34871_to_sparse_34879_changed_34910 = glam_release!(___active_34871_to_sparse_34879_changed_34910, glam_args)
                ___active_34871_to_sparse_34879_prev_34909 = glam_release!(___active_34871_to_sparse_34879_prev_34909, glam_args)
                ___active_34871_use_dense_34878_changed_34912 = glam_release!(___active_34871_use_dense_34878_changed_34912, glam_args)
                ___active_34871_use_dense_34878_prev_34911 = glam_release!(___active_34871_use_dense_34878_prev_34911, glam_args)
                __D_prev_34870_changed_34916 = glam_release!(__D_prev_34870_changed_34916, glam_args)
                __D_prev_34870_prev_34913 = glam_release!(__D_prev_34870_prev_34913, glam_args)
                __active_34871_changed_34920 = glam_release!(__active_34871_changed_34920, glam_args)
                __active_34871_prev_34917 = glam_release!(__active_34871_prev_34917, glam_args)
                __push_pull_condition_34888_changed_34922 = glam_release!(__push_pull_condition_34888_changed_34922, glam_args)
                __push_pull_condition_34888_prev_34921 = glam_release!(__push_pull_condition_34888_prev_34921, glam_args)
                __push_pull_condition_34895_changed_34924 = glam_release!(__push_pull_condition_34895_changed_34924, glam_args)
                __push_pull_condition_34895_prev_34923 = glam_release!(__push_pull_condition_34895_prev_34923, glam_args)
                __push_pull_cost_34886_changed_34926 = glam_release!(__push_pull_cost_34886_changed_34926, glam_args)
                __push_pull_cost_34886_prev_34925 = glam_release!(__push_pull_cost_34886_prev_34925, glam_args)
                __push_pull_cost_34887_changed_34928 = glam_release!(__push_pull_cost_34887_changed_34928, glam_args)
                __push_pull_cost_34887_prev_34927 = glam_release!(__push_pull_cost_34887_prev_34927, glam_args)
                __push_pull_cost_34893_changed_34930 = glam_release!(__push_pull_cost_34893_changed_34930, glam_args)
                __push_pull_cost_34893_prev_34929 = glam_release!(__push_pull_cost_34893_prev_34929, glam_args)
                __push_pull_cost_34894_changed_34932 = glam_release!(__push_pull_cost_34894_changed_34932, glam_args)
                __push_pull_cost_34894_prev_34931 = glam_release!(__push_pull_cost_34894_prev_34931, glam_args)
                _D_changed_34936 = glam_release!(_D_changed_34936, glam_args)
                _D_new_changed_34940 = glam_release!(_D_new_changed_34940, glam_args)
                _D_new_prev_34937 = glam_release!(_D_new_prev_34937, glam_args)
                _D_prev_34933 = glam_release!(_D_prev_34933, glam_args)
            end
            _changed_34896 = glam_release!(_changed_34896, glam_args)
            break
        end
        _changed_34941 = glam_release!(_changed_34941, glam_args)
        __active_34871_in_alt_34882 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_34871_in_alt_34882, D, ) = kernel_80a33f77497f4905aa0084438f459442(__active_34871_in_dense_34877, D, __active_34871_in_alt_34882)
        __active_34871_alt_34874 = glam_release!(__active_34871_alt_34874, glam_args)
        __active_34871_in_dense_34877 = glam_release!(__active_34871_in_dense_34877, glam_args)
        _D_prev_34870 = glam_release!(_D_prev_34870, glam_args)
        _active_34871 = glam_release!(_active_34871, glam_args)
        D_new = glam_release!(D_new, glam_args)
        if __active_34871_in_alt_34882[]
            __active_34871_in_alt_34882 = glam_release!(__active_34871_in_alt_34882, glam_args)
        else
            __active_34871_in_alt_34882 = glam_release!(__active_34871_in_alt_34882, glam_args)
        end
        break
    end
    _changed_34978 = glam_release!(_changed_34978, glam_args)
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
