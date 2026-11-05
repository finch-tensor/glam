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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#20420 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###active#20423_alt#20425_stored#20440, ##active#20423_nnz#20430, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, #init_arg#20420, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_e489c970a3494251a658c76794d8d840(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= 0
        v13[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v0,v12
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#20520 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#20423_alt#20425_stored#20440, ##active#20423_nnz#20430, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, #changed#20520, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3e99ee9ea52144af9b4f7b29d9e5573f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v0 .= Inf
        v0[identity(v1[] + 1)] := 0.0
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= true
        return v2,v3,v4,v5,v6,v14,v7,v8,v9,v10,v11,v12,v0,v13
    end
end)

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#20424 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###active#20423_alt#20425_stored#20440, ##active#20423_nnz#20430, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, #D_prev#20422, #init_arg#20424, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = 1
    Finch.@finch_kernel function kernel_474da88cf54349f28ff291135f12edcf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v19 = 1:v15
            v13[v19] <<Finch.initwrite(Inf)>>= v0[v19]
        end
        v14 .= 0
        v14[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v2,v3,v4,v5,v13,v14,v6,v7,v8,v9,v10,v11,v0,v12
    end
end)

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#20426 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###active#20423_alt#20425_stored#20440, ##active#20423_nnz#20430, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, #D_prev#20422, #init_arg#20426, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = 1
        v19 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_976b0c7340ba4dc59dd2b8711a9a719a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v22)
        v15 .= Inf
        for v23 = 1:v17
            if !isequal(v0[v23],Inf)
                for v24 = 1:v19
                    v15[v24] <<min>>= (v0[v23] + v1[v24,v23])
                end
            end
        end
        for v25 = 1:v22
            v0[v25] <<min>>= v15[v25]
        end
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v2,0)
        return v3,v4,v5,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v0,v1
    end
end)

# block kernel 4
# arguments: ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20423_in_dense#20427 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#20486 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#20423_alt#20425_stored#20440, ##active#20423_alt#20425, ##active#20423_in_dense#20427, ##active#20423_nnz#20430, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, #D_prev#20422, #changed#20486, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7cde1164a8b1415292294192f8a1a9bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= true
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v1,v15,v2,v3,v4,v5,v6,v16,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 5
# arguments: #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20423_in_dense#20427 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ###active#20423_alt#20425_stored#20440, ##active#20423_alt#20425, ##active#20423_in_dense#20427, ##active#20423_nnz#20430, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, #D_prev#20422, #active#20423, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = 1
        v21 = 1
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_190f619397584a6795b50d2f33069006(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v21,v23,v24)
        v16 .= Inf
        for v25 = 1:v18
            v16[v25] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v25],v1[v25]),v1[v25],Inf)
        end
        for v26 = 1:v23
            if !isequal(v16[v26],Inf)
                v0[v26] := v1[v26]
            end
        end
        v17 .= Inf
        for v27 = 1:v23
            if !isequal(v16[v27],Inf)
                for v28 = 1:v21
                    v17[v28] <<min>>= (v16[v27] + v2[v28,v27])
                end
            end
        end
        for v29 = 1:v24
            v1[v29] <<min>>= v17[v29]
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v16,v10,v11,v12,v13,v14,v15,v1,v17,v2
    end
end)

# block kernel 6
# arguments: ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20423_in_dense#20427 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#20446 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#20423_alt#20425_stored#20440, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_in_dense#20427, ##active#20423_nnz#20430, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, #D_prev#20422, #G_T#20433, #G_stored#20435, #active#20423, #changed#20446, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_48014b34525a45b6be2a072c8bd9c5b2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v22,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 7
# arguments: ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20423_in_dense#20427 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ####active#20423_alt#20425_stored#20440_prev#20447, ###active#20423_alt#20425_prev#20449, ###active#20423_alt#20425_stored#20440, ###active#20423_in_dense#20427_prev#20452, ###active#20423_nnz#20430_prev#20454, ###active#20423_stored#20431_prev#20456, ###active#20423_to_sparse#20429_prev#20458, ###active#20423_use_dense#20428_prev#20460, ##D_prev#20422_prev#20462, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_in_dense#20427, ##active#20423_nnz#20430, ##active#20423_prev#20465, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##push_pull_condition#20438_prev#20468, ##push_pull_condition#20445_prev#20470, ##push_pull_cost#20436_prev#20472, ##push_pull_cost#20437_prev#20474, ##push_pull_cost#20443_prev#20476, ##push_pull_cost#20444_prev#20478, #D_new_prev#20483, #D_prev#20422, #D_prev#20480, #G_T#20433, #G_stored#20435, #active#20423, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v39 = 1
        v40 = 1
        v41 = 1
        v42 = 1
        v43 = 1
    Finch.@finch_kernel function kernel_0b3b2ba72a6f4a5eb65d4e5da8d9e486(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= v0[]
        v23 .= Inf
        for v53 = 1:v39
            if !isequal(v1[v53],Inf)
                v23[v53] <<Finch.initwrite(Inf)>>= v1[v53]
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
        for v54 = 1:v40
            v29[v54] <<Finch.initwrite(Inf)>>= v7[v54]
        end
        v30 .= Inf
        for v55 = 1:v41
            v30[v55] <<Finch.initwrite(Inf)>>= v8[v55]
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
        for v56 = 1:v42
            v37[v56] <<Finch.initwrite(Inf)>>= v15[v56]
        end
        v38 .= Inf
        for v57 = 1:v43
            v38[v57] <<Finch.initwrite(Inf)>>= v16[v57]
        end
        return v22,v23,v0,v24,v25,v26,v27,v28,v29,v17,v18,v1,v2,v3,v30,v4,v5,v31,v32,v33,v34,v35,v36,v38,v7,v37,v19,v20,v8,v9,v10,v11,v12,v13,v14,v15,v21
    end
end)

# block kernel 8
# arguments: #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#20423_alt#20425_stored#20440_prev#20447, ###active#20423_alt#20425_prev#20449, ###active#20423_alt#20425_stored#20440, ###active#20423_in_dense#20427_prev#20452, ###active#20423_nnz#20430_prev#20454, ###active#20423_stored#20431_prev#20456, ###active#20423_to_sparse#20429_prev#20458, ###active#20423_use_dense#20428_prev#20460, ##D_prev#20422_prev#20462, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_nnz#20430, ##active#20423_prev#20465, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, ##push_pull_condition#20438_prev#20468, ##push_pull_condition#20445_prev#20470, ##push_pull_cost#20436_prev#20472, ##push_pull_cost#20437_prev#20474, ##push_pull_cost#20443_prev#20476, ##push_pull_cost#20444_prev#20478, #D_new_prev#20483, #D_prev#20422, #D_prev#20480, #G_T#20433, #G_stored#20435, #active#20423, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v36 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v37 = 1
        v49 = 1
    Finch.@finch_kernel function kernel_4db76fefbb52407f92987761e15ca24d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v49)
        v33 .= Inf
        for v50 = 1:v37
            v33[v50] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v50],v1[v50]),v1[v50],Inf)
        end
        v34 .= 0
        for v51 = 1:v49
            v34[] += !isequal(v33[v51],Inf)
        end
        v35 .= false
        v35[] <<Finch.initwrite(false)>>= (v34[] > (0.1 * finch_size(v33,0)))
        v36 .= false
        v36[] <<Finch.initwrite(false)>>= !(v35[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v34,v14,v15,v36,v35,v16,v17,v18,v19,v20,v21,v22,v0,v23,v24,v25,v33,v26,v27,v28,v29,v30,v31,v1,v32
    end
end)

# block kernel 9
# arguments: #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ####active#20423_alt#20425_stored#20440_prev#20447, ###active#20423_alt#20425_prev#20449, ###active#20423_alt#20425_stored#20440, ###active#20423_in_dense#20427_prev#20452, ###active#20423_nnz#20430_prev#20454, ###active#20423_stored#20431_prev#20456, ###active#20423_to_sparse#20429_prev#20458, ###active#20423_use_dense#20428_prev#20460, ##D_prev#20422_prev#20462, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_nnz#20430, ##active#20423_prev#20465, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, ##push_pull_condition#20438_prev#20468, ##push_pull_condition#20445_prev#20470, ##push_pull_cost#20436_prev#20472, ##push_pull_cost#20437_prev#20474, ##push_pull_cost#20443_prev#20476, ##push_pull_cost#20444_prev#20478, #D_new_prev#20483, #D_prev#20422, #D_prev#20480, #G_T#20433, #G_stored#20435, #active#20423, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v37 = 1
    Finch.@finch_kernel function kernel_07e55f36bb2a408595757804f99a5f61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v36 .= Inf
        for v50 = 1:v37
            if !isequal(v0[v50],Inf)
                v36[v50] <<Finch.initwrite(Inf)>>= v0[v50]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v36,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v0,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 10
# arguments: #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ####active#20423_alt#20425_stored#20440_prev#20447, ###active#20423_alt#20425_prev#20449, ###active#20423_alt#20425_stored#20440, ###active#20423_in_dense#20427_prev#20452, ###active#20423_nnz#20430_prev#20454, ###active#20423_stored#20431_prev#20456, ###active#20423_to_sparse#20429_prev#20458, ###active#20423_use_dense#20428_prev#20460, ##D_prev#20422_prev#20462, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_nnz#20430, ##active#20423_prev#20465, ##active#20423_to_sparse#20429, ##push_pull_condition#20438_prev#20468, ##push_pull_condition#20445_prev#20470, ##push_pull_cost#20436_prev#20472, ##push_pull_cost#20437_prev#20474, ##push_pull_cost#20443_prev#20476, ##push_pull_cost#20444_prev#20478, #D_new_prev#20483, #D_prev#20422, #D_prev#20480, #G_T#20433, #G_stored#20435, #active#20423, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v34 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v35 = 1
    Finch.@finch_kernel function kernel_a79f4a2d7b4a4e6fad0e23c2cb6ddf5f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34 .= Inf
        for v48 = 1:v35
            if !isequal(ifelse(!isequal(v0[v48],v1[v48]),v1[v48],Inf),Inf)
                v34[v48] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v0[v48],v1[v48]),v1[v48],Inf)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v0,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v1,v33
    end
end)

# block kernel 11
# arguments: ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#20423_alt#20425_stored#20440_prev#20447, ###active#20423_alt#20425_prev#20449, ###active#20423_alt#20425_stored#20440, ###active#20423_in_dense#20427_prev#20452, ###active#20423_nnz#20430_prev#20454, ###active#20423_stored#20431_prev#20456, ###active#20423_to_sparse#20429_prev#20458, ###active#20423_use_dense#20428_prev#20460, ##D_prev#20422_prev#20462, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_nnz#20430, ##active#20423_prev#20465, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, ##push_pull_condition#20438_prev#20468, ##push_pull_condition#20445_prev#20470, ##push_pull_cost#20436_prev#20472, ##push_pull_cost#20437_prev#20474, ##push_pull_cost#20443_prev#20476, ##push_pull_cost#20444_prev#20478, #D_new_prev#20483, #D_prev#20422, #D_prev#20480, #G_T#20433, #G_stored#20435, #active#20423, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2149cdf9155c41d5958d9675e22c7c49(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36)
        v36 .= false
        v36[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v13,v14,v0,v15,v36,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 12
# arguments: ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ####active#20423_alt#20425_stored#20440_prev#20447, ###active#20423_alt#20425_prev#20449, ###active#20423_alt#20425_stored#20440, ###active#20423_in_dense#20427_prev#20452, ###active#20423_nnz#20430_prev#20454, ###active#20423_stored#20431_prev#20456, ###active#20423_to_sparse#20429_prev#20458, ###active#20423_use_dense#20428_prev#20460, ##D_prev#20422_prev#20462, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_nnz#20430, ##active#20423_prev#20465, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, ##push_pull_condition#20438_prev#20468, ##push_pull_condition#20445_prev#20470, ##push_pull_cost#20436_prev#20472, ##push_pull_cost#20437_prev#20474, ##push_pull_cost#20443_prev#20476, ##push_pull_cost#20444_prev#20478, #D_new_prev#20483, #D_prev#20422, #D_prev#20480, #G_T#20433, #G_stored#20435, #active#20423, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v37 = 1
    Finch.@finch_kernel function kernel_deca0632d1204ce7976d0770ed4bfd0b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v36 .= Inf
        for v50 = 1:v37
            v36[v50] <<Finch.initwrite(Inf)>>= v0[v50]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v36,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 13
# arguments: ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20423_in_dense#20427 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#20423_alt#20425_stored#20440_prev#20447, ###active#20423_alt#20425_prev#20449, ###active#20423_alt#20425_stored#20440, ###active#20423_in_dense#20427_prev#20452, ###active#20423_nnz#20430_prev#20454, ###active#20423_stored#20431_prev#20456, ###active#20423_to_sparse#20429_prev#20458, ###active#20423_use_dense#20428_prev#20460, ##D_prev#20422_prev#20462, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_in_dense#20427, ##active#20423_nnz#20430, ##active#20423_prev#20465, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, ##push_pull_condition#20438_prev#20468, ##push_pull_condition#20445_prev#20470, ##push_pull_cost#20436_prev#20472, ##push_pull_cost#20437_prev#20474, ##push_pull_cost#20443_prev#20476, ##push_pull_cost#20444_prev#20478, #D_new_prev#20483, #D_prev#20422, #D_prev#20480, #G_T#20433, #G_stored#20435, #active#20423, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2d136c5137f74b81a77ad8d914440854(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v37 .= false
        v37[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v37,v13,v14,v15,v16,v0,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36
    end
end)

# block kernel 14
# arguments: #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20423_in_dense#20427 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#20423_alt#20425_stored#20440_prev#20447, ###active#20423_alt#20425_prev#20449, ###active#20423_alt#20425_stored#20440, ###active#20423_in_dense#20427_prev#20452, ###active#20423_nnz#20430_prev#20454, ###active#20423_stored#20431_prev#20456, ###active#20423_to_sparse#20429_prev#20458, ###active#20423_use_dense#20428_prev#20460, ##D_prev#20422_prev#20462, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_in_dense#20427, ##active#20423_nnz#20430, ##active#20423_prev#20465, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, ##push_pull_condition#20438_prev#20468, ##push_pull_condition#20445_prev#20470, ##push_pull_cost#20436_prev#20472, ##push_pull_cost#20437_prev#20474, ##push_pull_cost#20443_prev#20476, ##push_pull_cost#20444_prev#20478, #D_new_prev#20483, #D_prev#20422, #D_prev#20480, #G_T#20433, #G_stored#20435, #active#20423, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, G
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v38 = 1
    Finch.@finch_kernel function kernel_c6a3c4a08d61440f943a72e47deba93e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38)
        for v51 = 1:v38
            if !isequal(v0[v51],Inf)
                v2[v51] := v1[v51]
            end
        end
        v35 .= 0.0
        v35[] <<Finch.initwrite(0.0)>>= (max(finch_size(v3,0),1) * max(min(finch_size(v0,0),v4[]),1))
        v36 .= 0.0
        v36[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v5,0)),1) * max(v6[],1))
        v37 .= false
        v37[] <<Finch.initwrite(false)>>= (v35[] <= v36[])
        return v7,v8,v9,v10,v11,v12,v13,v14,v15,v4,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v2,v31,v3,v6,v0,v37,v32,v35,v36,v33,v34,v1,v5
    end
end)

# block kernel 15
# arguments: #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20423_in_dense#20427 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#21774 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ####active#20423_alt#20425_stored#20440_prev#20447, ###active#20423_alt#20425_prev#20449, ###active#20423_alt#20425_stored#20440, ###active#20423_in_dense#20427_prev#20452, ###active#20423_nnz#20430_prev#20454, ###active#20423_stored#20431_prev#20456, ###active#20423_to_sparse#20429_prev#20458, ###active#20423_use_dense#20428_prev#20460, ##D_prev#20422_prev#20462, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_in_dense#20427, ##active#20423_nnz#20430, ##active#20423_prev#20465, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, ##push_pull_condition#20438_prev#20468, ##push_pull_condition#20445_prev#20470, ##push_pull_cost#20436_prev#20472, ##push_pull_cost#20437_prev#20474, ##push_pull_cost#20443_prev#20476, ##push_pull_cost#20444_prev#20478, #D_new_prev#20483, #D_prev#20422, #D_prev#20480, #G_T#20433, #G_stored#20435, #active#20423, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v39 = Finch.ShortCircuitScalar{Inf, Float64}()
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_deffa6292e294ce4a4b3774cc7650dde(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
        v38 .= Inf
        for v54 = 1:v41
            v39 .= Inf
            for v55 = 1:v40
                v39[] <<min>>= (v0[v55] + v1[v55,v54])
            end
            v38[v54] <<min>>= v39[]
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v1,v29,v0,v30,v31,v32,v33,v34,v35,v36,v38,v37
    end
end)

# block kernel 16
# arguments: #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20423_in_dense#20427 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ####active#20423_alt#20425_stored#20440_prev#20447, ###active#20423_alt#20425_prev#20449, ###active#20423_alt#20425_stored#20440, ###active#20423_in_dense#20427_prev#20452, ###active#20423_nnz#20430_prev#20454, ###active#20423_stored#20431_prev#20456, ###active#20423_to_sparse#20429_prev#20458, ###active#20423_use_dense#20428_prev#20460, ##D_prev#20422_prev#20462, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_in_dense#20427, ##active#20423_nnz#20430, ##active#20423_prev#20465, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, ##push_pull_condition#20438_prev#20468, ##push_pull_condition#20445_prev#20470, ##push_pull_cost#20436_prev#20472, ##push_pull_cost#20437_prev#20474, ##push_pull_cost#20443_prev#20476, ##push_pull_cost#20444_prev#20478, #D_new_prev#20483, #D_prev#20422, #D_prev#20480, #G_T#20433, #G_stored#20435, #active#20423, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v39 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_be4b8c00a1724cf0b278f64ac97ed1cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v41)
        v38 .= Inf
        for v53 = 1:v39
            if !isequal(v0[v53],Inf)
                for v54 = 1:v41
                    v38[v54] <<min>>= (v0[v53] + v1[v54,v53])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v0,v31,v32,v33,v34,v35,v36,v37,v38,v1
    end
end)

# block kernel 17
# arguments: ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_in_dense#20427 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ####active#20423_alt#20425_stored#20440_prev#20447, ###active#20423_alt#20425_prev#20449, ###active#20423_in_dense#20427_prev#20452, ###active#20423_nnz#20430_prev#20454, ###active#20423_stored#20431_prev#20456, ###active#20423_to_sparse#20429_prev#20458, ###active#20423_use_dense#20428_prev#20460, ##D_prev#20422_prev#20462, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_in_dense#20427, ##active#20423_nnz#20430, ##active#20423_prev#20465, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, ##push_pull_condition#20438_prev#20468, ##push_pull_condition#20445_prev#20470, ##push_pull_cost#20436_prev#20472, ##push_pull_cost#20437_prev#20474, ##push_pull_cost#20443_prev#20476, ##push_pull_cost#20444_prev#20478, #D_new_prev#20483, #D_prev#20422, #D_prev#20480, #G_T#20433, #G_stored#20435, #active#20423, #push_pull_condition#20438, #push_pull_cost#20436, #push_pull_cost#20437, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v34 = 1
    Finch.@finch_kernel function kernel_79e64a05667740d3baeba03a420e60ab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        for v47 = 1:v34
            if !isequal(v0[v47],Inf)
                v2[v47] := v1[v47]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v2,v26,v27,v28,v29,v30,v31,v32,v1,v33
    end
end)

# block kernel 18
# arguments: #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20423_in_dense#20427 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ####active#20423_alt#20425_stored#20440_prev#20447, ###active#20423_alt#20425_prev#20449, ###active#20423_alt#20425_stored#20440, ###active#20423_in_dense#20427_prev#20452, ###active#20423_nnz#20430_prev#20454, ###active#20423_stored#20431_prev#20456, ###active#20423_to_sparse#20429_prev#20458, ###active#20423_use_dense#20428_prev#20460, ##D_prev#20422_prev#20462, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_in_dense#20427, ##active#20423_nnz#20430, ##active#20423_prev#20465, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, ##push_pull_condition#20438_prev#20468, ##push_pull_condition#20445_prev#20470, ##push_pull_cost#20436_prev#20472, ##push_pull_cost#20437_prev#20474, ##push_pull_cost#20443_prev#20476, ##push_pull_cost#20444_prev#20478, #D_new_prev#20483, #D_prev#20422, #D_prev#20480, #G_T#20433, #G_stored#20435, #active#20423, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b3350dc1848a4f7caf57a8135740ba87(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v35 .= 0.0
        v35[] <<Finch.initwrite(0.0)>>= (max(finch_size(v0,0),1) * max(min(v1[],v2[]),1))
        v36 .= 0.0
        v36[] <<Finch.initwrite(0.0)>>= (max(min(v1[],finch_size(v3,0)),1) * max(v4[],1))
        v37 .= false
        v37[] <<Finch.initwrite(false)>>= (v35[] <= v36[])
        return v5,v6,v1,v7,v8,v9,v10,v11,v12,v13,v2,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v0,v4,v30,v31,v37,v32,v33,v35,v36,v34,v3
    end
end)

# block kernel 19
# arguments: ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_in_dense#20427 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #short_circuit#22054 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: ####active#20423_alt#20425_stored#20440_prev#20447, ###active#20423_alt#20425_prev#20449, ###active#20423_alt#20425_stored#20440, ###active#20423_in_dense#20427_prev#20452, ###active#20423_nnz#20430_prev#20454, ###active#20423_stored#20431_prev#20456, ###active#20423_to_sparse#20429_prev#20458, ###active#20423_use_dense#20428_prev#20460, ##D_prev#20422_prev#20462, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_in_dense#20427, ##active#20423_nnz#20430, ##active#20423_prev#20465, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, ##push_pull_condition#20438_prev#20468, ##push_pull_condition#20445_prev#20470, ##push_pull_cost#20436_prev#20472, ##push_pull_cost#20437_prev#20474, ##push_pull_cost#20443_prev#20476, ##push_pull_cost#20444_prev#20478, #D_new_prev#20483, #D_prev#20422, #D_prev#20480, #G_T#20433, #G_stored#20435, #active#20423, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v39 = Finch.ShortCircuitScalar{Inf, Float64}()
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_625a9d047451402fa6b1ee6501339402(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
        v38 .= Inf
        for v54 = 1:v41
            v39 .= Inf
            for v55 = 1:v40
                v39[] <<min>>= (v0[Finch.follow(v55)] + v1[v55,v54])
            end
            v38[v54] <<min>>= v39[]
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v1,v28,v29,v30,v31,v32,v33,v34,v35,v36,v38,v37
    end
end)

# block kernel 20
# arguments: ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_in_dense#20427 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ####active#20423_alt#20425_stored#20440_prev#20447, ###active#20423_alt#20425_prev#20449, ###active#20423_alt#20425_stored#20440, ###active#20423_in_dense#20427_prev#20452, ###active#20423_nnz#20430_prev#20454, ###active#20423_stored#20431_prev#20456, ###active#20423_to_sparse#20429_prev#20458, ###active#20423_use_dense#20428_prev#20460, ##D_prev#20422_prev#20462, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_in_dense#20427, ##active#20423_nnz#20430, ##active#20423_prev#20465, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, ##push_pull_condition#20438_prev#20468, ##push_pull_condition#20445_prev#20470, ##push_pull_cost#20436_prev#20472, ##push_pull_cost#20437_prev#20474, ##push_pull_cost#20443_prev#20476, ##push_pull_cost#20444_prev#20478, #D_new_prev#20483, #D_prev#20422, #D_prev#20480, #G_T#20433, #G_stored#20435, #active#20423, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v39 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_5630d717324c4bf59dd04c30b899fe6c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v41)
        v38 .= Inf
        for v53 = 1:v39
            if !isequal(v0[v53],Inf)
                for v54 = 1:v41
                    v38[v54] <<min>>= (v0[v53] + v1[v54,v53])
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v1
    end
end)

# block kernel 21
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_stored#20440 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ####active#20423_alt#20425_stored#20440_prev#20447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_alt#20425 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###active#20423_alt#20425_prev#20449 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#20423_in_dense#20427 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_in_dense#20427_prev#20452 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_nnz#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20423_nnz#20430_prev#20454 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20423_stored#20431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###active#20423_stored#20431_prev#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20423_to_sparse#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_to_sparse#20429_prev#20458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_use_dense#20428 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_prev#20460 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#20422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_prev#20422_prev#20462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#20423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_prev#20465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #push_pull_condition#20438 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20438_prev#20468 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_condition#20445 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_prev#20470 :: FiberTensorFType(ElementLevelFType(fv=False)), #push_pull_cost#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20436_prev#20472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20437_prev#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20443_prev#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#20444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##push_pull_cost#20444_prev#20478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_prev#20480 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_prev#20483 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_T#20433_stored#20434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#20439_stored#20441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#20433 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ####active#20423_alt#20425_stored#20440_changed#20448 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_alt#20425_changed#20451 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_in_dense#20427_changed#20453 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_nnz#20430_changed#20455 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_stored#20431_changed#20457 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_to_sparse#20429_changed#20459 :: FiberTensorFType(ElementLevelFType(fv=False)), ###active#20423_use_dense#20428_changed#20461 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_prev#20422_changed#20464 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20423_changed#20467 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20438_changed#20469 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_condition#20445_changed#20471 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20436_changed#20473 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20437_changed#20475 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20443_changed#20477 :: FiberTensorFType(ElementLevelFType(fv=False)), ##push_pull_cost#20444_changed#20479 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_changed#20482 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_changed#20485 :: FiberTensorFType(ElementLevelFType(fv=False)), #changed#20446 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###active#20423_alt#20425_stored#20440, ##G_T#20433_stored#20434, ##G_T#20439_stored#20441, ##active#20423_alt#20425, ##active#20423_in_dense#20427, ##active#20423_nnz#20430, ##active#20423_stored#20431, ##active#20423_to_sparse#20429, ##active#20423_use_dense#20428, #D_prev#20422, #G_T#20433, #G_stored#20435, #active#20423, #changed#20446, #push_pull_condition#20438, #push_pull_condition#20445, #push_pull_cost#20436, #push_pull_cost#20437, #push_pull_cost#20443, #push_pull_cost#20444, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v61 = 1
        v63 = 1
    Finch.@finch_kernel function kernel_f45fa0fffb3f4207929fc215aacb3a0e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43,v44,v45,v46,v47,v48,v49,v50,v51,v52,v53,v54,v55,v56,v57,v58,v59,v61,v63)
        for v71 = 1:v58
            v0[v71] <<min>>= v1[v71]
        end
        v39 .= false
        v39[] <<Finch.initwrite(false)>>= !isequal(v2[],v3[])
        v40 .= false
        for v72 = 1:v59
            v40[] |= !isequal(v4[v72],v5[v72])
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
        for v73 = 1:v61
            v46[] |= !isequal(v16[v73],v17[v73])
        end
        v47 .= false
        for v74 = 1:v63
            v47[] |= !isequal(v18[v74],v19[v74])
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
        for v75 = 1:v57
            v54[] |= !isequal(v0[v75],v32[v75])
        end
        v55 .= false
        for v76 = 1:v58
            v55[] |= !isequal(v1[v76],v33[v76])
        end
        v56 .= false
        v56[] <<Finch.initwrite(false)>>= Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(Finch.or(v39[],v40[]),v41[]),v42[]),v43[]),v44[]),v45[]),v46[]),v47[]),v48[]),v49[]),v50[]),v51[]),v52[]),v53[]),v54[]),v55[])
        return v2,v34,v35,v4,v6,v8,v10,v12,v14,v16,v36,v37,v18,v56,v20,v22,v24,v26,v28,v30,v0,v1,v38
    end
end)

# block kernel 22
# arguments: ##active#20423_in_dense#20427 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#20423_in_alt#20432 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20423_in_alt#20432, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6fb38a019e624b3fb6519d148a429eea(v0,v1,v2)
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
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))

function sssp(G, source)
    local _init_arg_20420, ___active_20423_alt_20425_stored_20440, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, _changed_20520, _D_prev_20422, _init_arg_20424, _active_20423, D_new, _init_arg_20426, __active_20423_alt_20425, __active_20423_in_dense_20427, _changed_20486, _G_T_20433, _G_stored_20435, __G_T_20433_stored_20434, __G_T_20439_stored_20441, _changed_20446, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __active_20423_prev_20465, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_prev_20480, _D_new_prev_20483, _short_circuit_21774, _short_circuit_22054, ____active_20423_alt_20425_stored_20440_changed_20448, ___active_20423_alt_20425_changed_20451, ___active_20423_in_dense_20427_changed_20453, ___active_20423_nnz_20430_changed_20455, ___active_20423_stored_20431_changed_20457, ___active_20423_to_sparse_20429_changed_20459, ___active_20423_use_dense_20428_changed_20461, __D_prev_20422_changed_20464, __active_20423_changed_20467, __push_pull_condition_20438_changed_20469, __push_pull_condition_20445_changed_20471, __push_pull_cost_20436_changed_20473, __push_pull_cost_20437_changed_20475, __push_pull_cost_20443_changed_20477, __push_pull_cost_20444_changed_20479, _D_changed_20482, _D_new_changed_20485, __active_20423_in_alt_20432
    glam_args = (G, source, )
    _init_arg_20420 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (___active_20423_alt_20425_stored_20440, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _init_arg_20420, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, G, source, ) = kernel_e489c970a3494251a658c76794d8d840(G, ___active_20423_alt_20425_stored_20440, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, source, _init_arg_20420)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20420[]))), Int(_init_arg_20420[])))
    _init_arg_20420 = glam_release!(_init_arg_20420, glam_args)
    _changed_20520 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (___active_20423_alt_20425_stored_20440, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _changed_20520, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, ) = kernel_3e99ee9ea52144af9b4f7b29d9e5573f(D, source, ___active_20423_alt_20425_stored_20440, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, G, _changed_20520)
    while _changed_20520[]
        _changed_20520 = glam_release!(_changed_20520, glam_args)
        _D_prev_20422 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_20424 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (___active_20423_alt_20425_stored_20440, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _D_prev_20422, _init_arg_20424, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, ) = kernel_474da88cf54349f28ff291135f12edcf(D, ___active_20423_alt_20425_stored_20440, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, G, _D_prev_20422, _init_arg_20424, finch_size(D, 0))
        _active_20423 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20424[]))), Int(_init_arg_20424[])))
        _init_arg_20424 = glam_release!(_init_arg_20424, glam_args)
        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
        _init_arg_20426 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (___active_20423_alt_20425_stored_20440, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _D_prev_20422, _init_arg_20426, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, ) = kernel_976b0c7340ba4dc59dd2b8711a9a719a(D, G, _active_20423, ___active_20423_alt_20425_stored_20440, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _D_prev_20422, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D_new, _init_arg_20426, finch_size(D, 0), finch_size(G, 1), finch_size(D_new, 0))
        _active_20423 = glam_release!(_active_20423, glam_args)
        D_new = glam_release!(D_new, glam_args)
        __active_20423_alt_20425 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20426[]))), Int(_init_arg_20426[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_20426[])), Finch.PlusOneVector(Int64[])))
        _init_arg_20426 = glam_release!(_init_arg_20426, glam_args)
        __active_20423_in_dense_20427 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _changed_20486 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (___active_20423_alt_20425_stored_20440, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _D_prev_20422, _changed_20486, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, ) = kernel_7cde1164a8b1415292294192f8a1a9bd(___active_20423_alt_20425_stored_20440, __active_20423_alt_20425, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _D_prev_20422, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, __active_20423_in_dense_20427, _changed_20486)
        while _changed_20486[]
            _changed_20486 = glam_release!(_changed_20486, glam_args)
            _active_20423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_20422, 0), ))
            D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_20422, 0), ))
            (___active_20423_alt_20425_stored_20440, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _D_prev_20422, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, D_new, G, ) = kernel_190f619397584a6795b50d2f33069006(_D_prev_20422, D, G, ___active_20423_alt_20425_stored_20440, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, _active_20423, D_new, finch_size(_D_prev_20422, 0), finch_size(G, 1), finch_size(_active_20423, 0), finch_size(D_new, 0))
            _G_T_20433 = glam_transpose(G, (1, 0,))
            _G_stored_20435 = glam_dimension_size(G, 1)
            __G_T_20433_stored_20434 = glam_dimension_size(_G_T_20433, 1)
            __G_T_20439_stored_20441 = glam_dimension_size(_G_T_20433, 1)
            _changed_20446 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (___active_20423_alt_20425_stored_20440, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _D_prev_20422, _G_T_20433, _G_stored_20435, _active_20423, _changed_20446, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, D_new, G, ) = kernel_48014b34525a45b6be2a072c8bd9c5b2(___active_20423_alt_20425_stored_20440, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _D_prev_20422, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, D_new, G, _changed_20446)
            while _changed_20446[]
                _changed_20446 = glam_release!(_changed_20446, glam_args)
                ____active_20423_alt_20425_stored_20440_prev_20447 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                ___active_20423_alt_20425_prev_20449 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_20423_alt_20425, 0), ))
                ___active_20423_in_dense_20427_prev_20452 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_20423_nnz_20430_prev_20454 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                ___active_20423_stored_20431_prev_20456 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                ___active_20423_to_sparse_20429_prev_20458 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_20423_use_dense_20428_prev_20460 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __D_prev_20422_prev_20462 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_20422, 0), ))
                __active_20423_prev_20465 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_active_20423, 0), ))
                __push_pull_condition_20438_prev_20468 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_condition_20445_prev_20470 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_cost_20436_prev_20472 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __push_pull_cost_20437_prev_20474 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __push_pull_cost_20443_prev_20476 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __push_pull_cost_20444_prev_20478 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _D_prev_20480 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D, 0), ))
                _D_new_prev_20483 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(D_new, 0), ))
                (____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, ) = kernel_0b3b2ba72a6f4a5eb65d4e5da8d9e486(___active_20423_alt_20425_stored_20440, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _D_prev_20422, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, D_new, __G_T_20433_stored_20434, __G_T_20439_stored_20441, _G_T_20433, _G_stored_20435, G, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __active_20423_prev_20465, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_prev_20480, _D_new_prev_20483, finch_size(__active_20423_alt_20425, 0), finch_size(_D_prev_20422, 0), finch_size(_active_20423, 0), finch_size(D, 0), finch_size(D_new, 0))
                D_new = glam_release!(D_new, glam_args)
                if __active_20423_in_dense_20427[]
                    __active_20423_in_dense_20427 = glam_release!(__active_20423_in_dense_20427, glam_args)
                    _active_20423 = glam_release!(_active_20423, glam_args)
                    _active_20423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_D_prev_20422, 0), ))
                    __active_20423_nnz_20430 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_20423_use_dense_20428 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_20423_to_sparse_20429 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, ) = kernel_4db76fefbb52407f92987761e15ca24d(_D_prev_20422, D, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_prev_20465, __active_20423_stored_20431, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20480, _G_T_20433, _G_stored_20435, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, G, _active_20423, __active_20423_nnz_20430, __active_20423_use_dense_20428, __active_20423_to_sparse_20429, finch_size(_D_prev_20422, 0), finch_size(_active_20423, 0))
                    if __active_20423_to_sparse_20429[]
                        __active_20423_alt_20425 = glam_release!(__active_20423_alt_20425, glam_args)
                        __active_20423_alt_20425 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_20423, 0), ))
                        (____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, ) = kernel_07e55f36bb2a408595757804f99a5f61(_active_20423, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, __active_20423_alt_20425, finch_size(_active_20423, 0))
                    end
                else
                    __active_20423_in_dense_20427 = glam_release!(__active_20423_in_dense_20427, glam_args)
                    __active_20423_alt_20425 = glam_release!(__active_20423_alt_20425, glam_args)
                    __active_20423_alt_20425 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_prev_20422, 0), ))
                    (____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_to_sparse_20429, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, ) = kernel_a79f4a2d7b4a4e6fad0e23c2cb6ddf5f(_D_prev_20422, D, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_to_sparse_20429, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, G, __active_20423_alt_20425, finch_size(_D_prev_20422, 0))
                    __active_20423_stored_20431 = glam_dimension_size(__active_20423_alt_20425, 0)
                    __active_20423_use_dense_20428 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, ) = kernel_2149cdf9155c41d5958d9675e22c7c49(__active_20423_stored_20431, __active_20423_alt_20425, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_to_sparse_20429, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, __active_20423_use_dense_20428)
                    if __active_20423_use_dense_20428[]
                        _active_20423 = glam_release!(_active_20423, glam_args)
                        _active_20423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(__active_20423_alt_20425, 0), ))
                        (____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, ) = kernel_deca0632d1204ce7976d0770ed4bfd0b(__active_20423_alt_20425, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, _active_20423, finch_size(__active_20423_alt_20425, 0))
                    end
                end
                __active_20423_in_dense_20427 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, ) = kernel_2d136c5137f74b81a77ad8d914440854(__active_20423_use_dense_20428, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, __active_20423_in_dense_20427)
                if __active_20423_use_dense_20428[]
                    _push_pull_cost_20436 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_20437 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_20438 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, ) = kernel_c6a3c4a08d61440f943a72e47deba93e(_active_20423, D, _D_prev_20422, _G_T_20433, __G_T_20433_stored_20434, G, _G_stored_20435, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20480, _push_pull_condition_20445, _push_pull_cost_20443, _push_pull_cost_20444, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_condition_20438, finch_size(_active_20423, 0))
                    if _push_pull_condition_20438[]
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_20433, 0), ))
                        _short_circuit_21774 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, D_new, G, ) = kernel_deffa6292e294ce4a4b3774cc7650dde(_active_20423, _G_T_20433, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_stored_20435, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, D_new, _short_circuit_21774, finch_size(_active_20423, 0), finch_size(_G_T_20433, 0))
                        _short_circuit_21774 = glam_release!(_short_circuit_21774, glam_args)
                    else
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, D_new, G, ) = kernel_be4b8c00a1724cf0b278f64ac97ed1cf(_active_20423, G, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, D_new, finch_size(_active_20423, 0), finch_size(G, 1))
                    end
                else
                    (____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_cost_20436, _push_pull_cost_20437, D, G, ) = kernel_79e64a05667740d3baeba03a420e60ab(__active_20423_alt_20425, D, _D_prev_20422, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_cost_20436, _push_pull_cost_20437, G, finch_size(__active_20423_alt_20425, 0))
                    ___active_20423_alt_20425_stored_20440 = glam_dimension_size(__active_20423_alt_20425, 0)
                    _push_pull_cost_20443 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_cost_20444 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _push_pull_condition_20445 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, ) = kernel_b3350dc1848a4f7caf57a8135740ba87(_G_T_20433, ___active_20423_alt_20425_stored_20440, __G_T_20439_stored_20441, G, _G_stored_20435, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _active_20423, _push_pull_condition_20438, _push_pull_cost_20436, _push_pull_cost_20437, D, _push_pull_cost_20443, _push_pull_cost_20444, _push_pull_condition_20445)
                    if _push_pull_condition_20445[]
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_G_T_20433, 0), ))
                        _short_circuit_22054 = Finch.ShortCircuitScalar{Inf, Float64}()
                        (____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, D_new, G, ) = kernel_625a9d047451402fa6b1ee6501339402(__active_20423_alt_20425, _G_T_20433, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, G, D_new, _short_circuit_22054, finch_size(__active_20423_alt_20425, 0), finch_size(_G_T_20433, 0))
                        _short_circuit_22054 = glam_release!(_short_circuit_22054, glam_args)
                    else
                        D_new = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 1), ))
                        (____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, D_new, G, ) = kernel_5630d717324c4bf59dd04c30b899fe6c(__active_20423_alt_20425, G, ____active_20423_alt_20425_stored_20440_prev_20447, ___active_20423_alt_20425_prev_20449, ___active_20423_alt_20425_stored_20440, ___active_20423_in_dense_20427_prev_20452, ___active_20423_nnz_20430_prev_20454, ___active_20423_stored_20431_prev_20456, ___active_20423_to_sparse_20429_prev_20458, ___active_20423_use_dense_20428_prev_20460, __D_prev_20422_prev_20462, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_prev_20465, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, __push_pull_condition_20438_prev_20468, __push_pull_condition_20445_prev_20470, __push_pull_cost_20436_prev_20472, __push_pull_cost_20437_prev_20474, __push_pull_cost_20443_prev_20476, __push_pull_cost_20444_prev_20478, _D_new_prev_20483, _D_prev_20422, _D_prev_20480, _G_T_20433, _G_stored_20435, _active_20423, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, D_new, finch_size(__active_20423_alt_20425, 0), finch_size(G, 1))
                    end
                end
                ____active_20423_alt_20425_stored_20440_changed_20448 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_20423_alt_20425_changed_20451 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_20423_in_dense_20427_changed_20453 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_20423_nnz_20430_changed_20455 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_20423_stored_20431_changed_20457 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_20423_to_sparse_20429_changed_20459 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_20423_use_dense_20428_changed_20461 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __D_prev_20422_changed_20464 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_20423_changed_20467 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_condition_20438_changed_20469 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_condition_20445_changed_20471 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_cost_20436_changed_20473 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_cost_20437_changed_20475 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_cost_20443_changed_20477 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __push_pull_cost_20444_changed_20479 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_changed_20482 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _D_new_changed_20485 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                _changed_20446 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___active_20423_alt_20425_stored_20440, __G_T_20433_stored_20434, __G_T_20439_stored_20441, __active_20423_alt_20425, __active_20423_in_dense_20427, __active_20423_nnz_20430, __active_20423_stored_20431, __active_20423_to_sparse_20429, __active_20423_use_dense_20428, _D_prev_20422, _G_T_20433, _G_stored_20435, _active_20423, _changed_20446, _push_pull_condition_20438, _push_pull_condition_20445, _push_pull_cost_20436, _push_pull_cost_20437, _push_pull_cost_20443, _push_pull_cost_20444, D, D_new, G, ) = kernel_f45fa0fffb3f4207929fc215aacb3a0e(D, D_new, ___active_20423_alt_20425_stored_20440, ____active_20423_alt_20425_stored_20440_prev_20447, __active_20423_alt_20425, ___active_20423_alt_20425_prev_20449, __active_20423_in_dense_20427, ___active_20423_in_dense_20427_prev_20452, __active_20423_nnz_20430, ___active_20423_nnz_20430_prev_20454, __active_20423_stored_20431, ___active_20423_stored_20431_prev_20456, __active_20423_to_sparse_20429, ___active_20423_to_sparse_20429_prev_20458, __active_20423_use_dense_20428, ___active_20423_use_dense_20428_prev_20460, _D_prev_20422, __D_prev_20422_prev_20462, _active_20423, __active_20423_prev_20465, _push_pull_condition_20438, __push_pull_condition_20438_prev_20468, _push_pull_condition_20445, __push_pull_condition_20445_prev_20470, _push_pull_cost_20436, __push_pull_cost_20436_prev_20472, _push_pull_cost_20437, __push_pull_cost_20437_prev_20474, _push_pull_cost_20443, __push_pull_cost_20443_prev_20476, _push_pull_cost_20444, __push_pull_cost_20444_prev_20478, _D_prev_20480, _D_new_prev_20483, __G_T_20433_stored_20434, __G_T_20439_stored_20441, _G_T_20433, _G_stored_20435, G, ____active_20423_alt_20425_stored_20440_changed_20448, ___active_20423_alt_20425_changed_20451, ___active_20423_in_dense_20427_changed_20453, ___active_20423_nnz_20430_changed_20455, ___active_20423_stored_20431_changed_20457, ___active_20423_to_sparse_20429_changed_20459, ___active_20423_use_dense_20428_changed_20461, __D_prev_20422_changed_20464, __active_20423_changed_20467, __push_pull_condition_20438_changed_20469, __push_pull_condition_20445_changed_20471, __push_pull_cost_20436_changed_20473, __push_pull_cost_20437_changed_20475, __push_pull_cost_20443_changed_20477, __push_pull_cost_20444_changed_20479, _D_changed_20482, _D_new_changed_20485, _changed_20446, finch_size(D, 0), finch_size(D_new, 0), finch_size(__active_20423_alt_20425, 0), finch_size(_D_prev_20422, 0), finch_size(_active_20423, 0))
                ____active_20423_alt_20425_stored_20440_changed_20448 = glam_release!(____active_20423_alt_20425_stored_20440_changed_20448, glam_args)
                ____active_20423_alt_20425_stored_20440_prev_20447 = glam_release!(____active_20423_alt_20425_stored_20440_prev_20447, glam_args)
                ___active_20423_alt_20425_changed_20451 = glam_release!(___active_20423_alt_20425_changed_20451, glam_args)
                ___active_20423_alt_20425_prev_20449 = glam_release!(___active_20423_alt_20425_prev_20449, glam_args)
                ___active_20423_in_dense_20427_changed_20453 = glam_release!(___active_20423_in_dense_20427_changed_20453, glam_args)
                ___active_20423_in_dense_20427_prev_20452 = glam_release!(___active_20423_in_dense_20427_prev_20452, glam_args)
                ___active_20423_nnz_20430_changed_20455 = glam_release!(___active_20423_nnz_20430_changed_20455, glam_args)
                ___active_20423_nnz_20430_prev_20454 = glam_release!(___active_20423_nnz_20430_prev_20454, glam_args)
                ___active_20423_stored_20431_changed_20457 = glam_release!(___active_20423_stored_20431_changed_20457, glam_args)
                ___active_20423_stored_20431_prev_20456 = glam_release!(___active_20423_stored_20431_prev_20456, glam_args)
                ___active_20423_to_sparse_20429_changed_20459 = glam_release!(___active_20423_to_sparse_20429_changed_20459, glam_args)
                ___active_20423_to_sparse_20429_prev_20458 = glam_release!(___active_20423_to_sparse_20429_prev_20458, glam_args)
                ___active_20423_use_dense_20428_changed_20461 = glam_release!(___active_20423_use_dense_20428_changed_20461, glam_args)
                ___active_20423_use_dense_20428_prev_20460 = glam_release!(___active_20423_use_dense_20428_prev_20460, glam_args)
                __D_prev_20422_changed_20464 = glam_release!(__D_prev_20422_changed_20464, glam_args)
                __D_prev_20422_prev_20462 = glam_release!(__D_prev_20422_prev_20462, glam_args)
                __active_20423_changed_20467 = glam_release!(__active_20423_changed_20467, glam_args)
                __active_20423_prev_20465 = glam_release!(__active_20423_prev_20465, glam_args)
                __push_pull_condition_20438_changed_20469 = glam_release!(__push_pull_condition_20438_changed_20469, glam_args)
                __push_pull_condition_20438_prev_20468 = glam_release!(__push_pull_condition_20438_prev_20468, glam_args)
                __push_pull_condition_20445_changed_20471 = glam_release!(__push_pull_condition_20445_changed_20471, glam_args)
                __push_pull_condition_20445_prev_20470 = glam_release!(__push_pull_condition_20445_prev_20470, glam_args)
                __push_pull_cost_20436_changed_20473 = glam_release!(__push_pull_cost_20436_changed_20473, glam_args)
                __push_pull_cost_20436_prev_20472 = glam_release!(__push_pull_cost_20436_prev_20472, glam_args)
                __push_pull_cost_20437_changed_20475 = glam_release!(__push_pull_cost_20437_changed_20475, glam_args)
                __push_pull_cost_20437_prev_20474 = glam_release!(__push_pull_cost_20437_prev_20474, glam_args)
                __push_pull_cost_20443_changed_20477 = glam_release!(__push_pull_cost_20443_changed_20477, glam_args)
                __push_pull_cost_20443_prev_20476 = glam_release!(__push_pull_cost_20443_prev_20476, glam_args)
                __push_pull_cost_20444_changed_20479 = glam_release!(__push_pull_cost_20444_changed_20479, glam_args)
                __push_pull_cost_20444_prev_20478 = glam_release!(__push_pull_cost_20444_prev_20478, glam_args)
                _D_changed_20482 = glam_release!(_D_changed_20482, glam_args)
                _D_new_changed_20485 = glam_release!(_D_new_changed_20485, glam_args)
                _D_new_prev_20483 = glam_release!(_D_new_prev_20483, glam_args)
                _D_prev_20480 = glam_release!(_D_prev_20480, glam_args)
            end
            _changed_20446 = glam_release!(_changed_20446, glam_args)
            break
        end
        _changed_20486 = glam_release!(_changed_20486, glam_args)
        __active_20423_in_alt_20432 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_20423_in_alt_20432, D, ) = kernel_6fb38a019e624b3fb6519d148a429eea(__active_20423_in_dense_20427, D, __active_20423_in_alt_20432)
        __active_20423_alt_20425 = glam_release!(__active_20423_alt_20425, glam_args)
        __active_20423_in_dense_20427 = glam_release!(__active_20423_in_dense_20427, glam_args)
        _D_prev_20422 = glam_release!(_D_prev_20422, glam_args)
        _active_20423 = glam_release!(_active_20423, glam_args)
        D_new = glam_release!(D_new, glam_args)
        if __active_20423_in_alt_20432[]
            __active_20423_in_alt_20432 = glam_release!(__active_20423_in_alt_20432, glam_args)
        else
            __active_20423_in_alt_20432 = glam_release!(__active_20423_in_alt_20432, glam_args)
        end
        break
    end
    _changed_20520 = glam_release!(_changed_20520, glam_args)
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
