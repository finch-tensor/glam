module Glam_pagerank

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#44378 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#44378, G, damping, max_iter, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_aeaa981a91a04cbc813a6a3d20d50449(v0,v1,v2,v3,v4)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#44374 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#44375 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#44384 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#44384, #degree#44374, #rank#44375, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = 1
        v13 = 1
        v14 = 1
        v15 = 1
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_28a235d9298446e692630a3beee25b85(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v5 .= 0.0
        for v18 = 1:v12
            for v19 = 1:v13
                v5[v18] += v0[v19,v18]
            end
        end
        v6 .= 0.0
        for v20 = 1:v15
            v6[v20] <<Finch.initwrite(0.0)>>= (max(v5[v20],1) / v1[])
        end
        v5 .= 0.0
        for v21 = 1:v16
            v5[v21] <<Finch.initwrite(0.0)>>= v6[v21]
        end
        v7 .= 0.0
        v7[] <<Finch.initwrite(0.0)>>= ((1.0 - v1[]) / finch_size(v0,0))
        v2 .= 0.0
        for v22 = 1:v14
            v2[v22] <<Finch.initwrite(0.0)>>= 1.0
        end
        v8 .= 0.0
        for v23 = 1:v14
            v8[v23] <<Finch.initwrite(0.0)>>= (v2[v23] / finch_size(v0,0))
        end
        v2 .= 0.0
        for v24 = 1:v17
            v2[v24] <<Finch.initwrite(0.0)>>= v8[v24]
        end
        v9 .= 0.0
        v9[] <<Finch.initwrite(0.0)>>= 1.0
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= 0
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= Finch.and((v10[] < v3[]),(v9[] > v4[]))
        return v11,v6,v8,v0,v5,v10,v3,v2,v7,v4
    end
end)

# block kernel 2
# arguments: #rank#44375 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#44374 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#44393 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #degree#44374, #init_arg#44393, #rank#44375, #weight_prev#44385, G, degree, iter, max_iter, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_0c42fdbb03c34394893d8c691d9ec5d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        v8 .= 0.0
        for v18 = 1:v11
            v8[v18] <<Finch.initwrite(0.0)>>= (v0[v18] / v1[v18])
        end
        v9 .= 0.0
        for v19 = 1:v16
            v9[v19] <<Finch.initwrite(0.0)>>= v8[v19]
        end
        v10 .= 0
        v10[] <<Finch.initwrite(0)>>= finch_size(v8,0)
        return v1,v10,v0,v9,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#44375 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#44374 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#44376 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#44384 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#44392 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#44386, #condition#44384, #degree#44374, #init_arg#44392, #new_rank#44376, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = 1
        v18 = 1
        v20 = 1
        v25 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_6db2e7ee83dc46fcaa4e37b180e8a999(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v25,v26)
        v11 .= 0.0
        for v28 = 1:v17
            if !isequal(v1[v28],0.0)
                for v29 = 1:v18
                    v11[v29] += (v0[v29,v28] * v1[v28])
                end
            end
        end
        v12 .= 0.0
        for v30 = 1:v25
            v12[v30] <<Finch.initwrite(0.0)>>= (v11[v30] + v2[])
        end
        v13 .= 0.0
        for v31 = 1:v20
            v13[] += abs((v3[v31] - v12[v31]))
        end
        v14 .= 0.0
        for v32 = 1:v26
            v14[v32] <<Finch.initwrite(0.0)>>= v12[v32]
        end
        v4[] += 1
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= Finch.and((v4[] < v5[]),(v13[] > v6[]))
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v12,0)
        return v7,v15,v8,v16,v12,v11,v9,v0,v10,v4,v5,v14,v2,v6
    end
end)

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#44384 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#44374 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#44376 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#44395 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_nonfill#44390, #active#44386, #condition#44384, #degree#44374, #init_arg#44395, #new_rank#44376, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_06cb3319cd054a0f926ea780b8a4b3b9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= false
        for v28 = 1:v16
            for v29 = 1:v17
                if !isequal(!isequal(v0[v29,v28],0),false)
                    v14[v29,v28] <<Finch.initwrite(false)>>= !isequal(v0[v29,v28],0)
                end
            end
        end
        v15 .= 0
        v15[] <<Finch.initwrite(0)>>= finch_size(v1,0)
        return v14,v2,v3,v4,v15,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 5
# arguments: #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#44384 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#44374 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#44376 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#44403 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #condition#44384, #degree#44374, #init_arg#44403, #new_rank#44376, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_7c31560966dc44e8a80922f90a0574d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= true
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v15,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 6
# arguments: ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#44384 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#44374 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#44376 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #condition#44384, #degree#44374, #new_rank#44376, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_64b2aeb16d4642e7a039dd2cbcc846dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v16,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 7
# arguments: #new_rank#44376 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#44374 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#44388 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#44389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#44384 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #active#44386, #active_result#44391, #condition#44384, #new_rank#44376, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v25 = 1
        v27 = 1
        v28 = 1
        v31 = 1
        v36 = 1
        v37 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_36f2cb91a101481c9301f9d9e700f36a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v27,v28,v31,v36,v37,v39)
        v16 .= 0.0
        for v40 = 1:v23
            v16[v40] <<Finch.initwrite(0.0)>>= (v0[v40] / v1[v40])
        end
        v17 .= false
        for v41 = 1:v25
            v17[v41] <<Finch.initwrite(false)>>= (abs((v2[v41] - v16[v41])) > (0.0001 * abs(v2[v41])))
        end
        for v42 = 1:v36
            if v17[v42]
                v2[v42] := v16[v42]
            end
        end
        v18 .= false
        for v43 = 1:v36
            if !isequal(v17[v43],false)
                for v44 = 1:v27
                    v18[v44] |= Finch.and(v17[v43],v3[v44,v43])
                end
            end
        end
        v19 .= 0.0
        for v45 = 1:v28
            if !isequal(v16[v45],0.0)
                for v46 = 1:v37
                    v19[v46] += (ifelse(v18[v46],1,0) * v4[v46,v45] * v16[v45])
                end
            end
        end
        v20 .= 0.0
        for v47 = 1:v37
            v20[v47] <<Finch.initwrite(0.0)>>= ifelse(v18[v47],v19[v47],v5[v47])
        end
        v0 .= 0.0
        for v48 = 1:v39
            v0[v48] <<Finch.initwrite(0.0)>>= (v20[v48] + v6[])
        end
        v21 .= 0.0
        for v49 = 1:v31
            v21[] += abs((v7[v49] - v0[v49]))
        end
        v7 .= 0.0
        for v50 = 1:v23
            v7[v50] <<Finch.initwrite(0.0)>>= v0[v50]
        end
        v8[] += 1
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= Finch.and((v8[] < v9[]),(v21[] > v10[]))
        return v11,v12,v13,v14,v3,v17,v18,v22,v0,v20,v2,v4,v15,v8,v9,v7,v6,v10
    end
end)

# block kernel 8
# arguments: #new_rank#44376 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = 1
    Finch.@finch_kernel function kernel_ef1f15069faa40ff8ff7e1d8e70a9db7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= 0.0
        for v32 = 1:v18
            v17[v32] <<Finch.initwrite(0.0)>>= (v0[v32] / v1[v32])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 9
# arguments: #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#44386_nnz#44407 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#44386_use_dense#44405 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#44386_to_sparse#44406 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#44386_alt#44402, ##active#44386_to_sparse#44406, ##active#44386_use_dense#44405, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_466b2b43120742a490c91309e46be6e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v31)
        v15 .= false
        for v32 = 1:v19
            v15[v32] <<Finch.initwrite(false)>>= (abs((v0[v32] - v1[v32])) > (0.0001 * abs(v0[v32])))
        end
        v16 .= 0
        for v33 = 1:v31
            v16[] += !isequal(v15[v33],false)
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * finch_size(v15,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v18,v17,v3,v4,v5,v15,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

# block kernel 10
# arguments: #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#44386_use_dense#44405 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#44386_alt#44402, ##active#44386_use_dense#44405, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_b71c501cc6da454b8b94a91a32665823(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= false
        for v30 = 1:v17
            if !isequal(v0[v30],false)
                v16[v30] <<Finch.initwrite(false)>>= v0[v30]
            end
        end
        return v16,v1,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 11
# arguments: #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#44386_alt#44402, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_9c562c4fb4ee4e8cb8e4df5a5f6d3870(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v29 = 1:v16
            if !isequal((abs((v0[v29] - v1[v29])) > (0.0001 * abs(v0[v29]))),false)
                v15[v29] <<Finch.initwrite(false)>>= (abs((v0[v29] - v1[v29])) > (0.0001 * abs(v0[v29])))
            end
        end
        return v15,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

# block kernel 12
# arguments: ##active#44386_stored#44408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#44386_use_dense#44405 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#44386_alt#44402, ##active#44386_use_dense#44405, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6a63e01d16b9416ea7f63a9ef034238c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 13
# arguments: ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_use_dense#44405 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#44386_alt#44402, ##active#44386_use_dense#44405, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = 1
    Finch.@finch_kernel function kernel_cfc42d4329fd40fab7bbf68999987ff1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= false
        for v30 = 1:v17
            v16[v30] <<Finch.initwrite(false)>>= v0[v30]
        end
        return v0,v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 14
# arguments: ##active#44386_use_dense#44405 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active#44386_use_dense#44405, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_dddf3bbb0a944e1fa1d52f526d2864e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v17,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 15
# arguments: #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = 1
    Finch.@finch_kernel function kernel_83509555e865465184f14758804f0bd8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v30 = 1:v17
            if v0[v30]
                v2[v30] := v1[v30]
            end
        end
        return v3,v4,v5,v6,v7,v0,v8,v9,v2,v10,v11,v12,v13,v14,v15,v16,v1
    end
end)

# block kernel 16
# arguments: #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_nnz#44399 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#44391_use_dense#44397 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_to_sparse#44398 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_to_sparse#44398, ##active_result#44391_use_dense#44397, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v21 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_ba3f41ac72e94cb3ac684cb904d605f5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v31)
        v15 .= false
        for v32 = 1:v19
            if !isequal(v0[v32],false)
                for v33 = 1:v21
                    v15[v33] |= Finch.and(v0[v32],v1[v33,v32])
                end
            end
        end
        v16 .= 0
        for v34 = 1:v31
            v16[] += !isequal(v15[v34],false)
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * finch_size(v15,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v18,v17,v1,v0,v15,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 17
# arguments: #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_use_dense#44397 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_use_dense#44397, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_ef4d7b8bcc1d4c938e16f185fd7af375(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= false
        for v30 = 1:v17
            if !isequal(v0[v30],false)
                v16[v30] <<Finch.initwrite(false)>>= v0[v30]
            end
        end
        return v1,v2,v16,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 18
# arguments: #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_736ab038be6842bdb312196aa04a239c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= false
        for v29 = 1:v16
            if !isequal(v0[v29],false)
                for v30 = 1:v18
                    if !isequal(Finch.and(v0[v29],v1[v30,v29]),false)
                        v15[v30] |= Finch.and(v0[v29],v1[v30,v29])
                    end
                end
            end
        end
        return v2,v3,v15,v1,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 19
# arguments: ##active_result#44391_stored#44400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#44391_use_dense#44397 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_use_dense#44397, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_271b8f29a24e4984893a447106a90439(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v1,v17,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 20
# arguments: ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_use_dense#44397 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_use_dense#44397, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = 1
    Finch.@finch_kernel function kernel_5df97d35a6e64e71879534a0854f33ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= false
        for v30 = 1:v17
            v16[v30] <<Finch.initwrite(false)>>= v0[v30]
        end
        return v1,v2,v0,v3,v4,v5,v16,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 21
# arguments: ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = 1
    Finch.@finch_kernel function kernel_ace49460bd704ed984c66aab181b063b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v30 = 1:v17
            if v0[v30]
                v2[v30] := v1[v30]
            end
        end
        return v0,v3,v4,v5,v6,v7,v8,v9,v2,v10,v11,v12,v13,v14,v15,v16,v1
    end
end)

# block kernel 22
# arguments: ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_nnz#44399 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#44391_use_dense#44397 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_to_sparse#44398 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_to_sparse#44398, ##active_result#44391_use_dense#44397, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v21 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_a128c2fb2bad45b4aaf06ed7f7df15ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v31)
        v15 .= false
        for v32 = 1:v19
            if !isequal(v0[v32],false)
                for v33 = 1:v21
                    v15[v33] |= Finch.and(v0[v32],v1[v33,v32])
                end
            end
        end
        v16 .= 0
        for v34 = 1:v31
            v16[] += !isequal(v15[v34],false)
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * finch_size(v15,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v0,v2,v3,v18,v17,v1,v4,v15,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 23
# arguments: #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_use_dense#44397 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_use_dense#44397, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_ef4d7b8bcc1d4c938e16f185fd7af375

# block kernel 24
# arguments: ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_d9ea07b096104ff4961ef965448183bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= false
        for v29 = 1:v16
            if !isequal(v0[v29],false)
                for v30 = 1:v18
                    if !isequal(Finch.and(v0[v29],v1[v30,v29]),false)
                        v15[v30] |= Finch.and(v0[v29],v1[v30,v29])
                    end
                end
            end
        end
        return v0,v2,v15,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 25
# arguments: ##active_result#44391_stored#44400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#44391_use_dense#44397 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_use_dense#44397, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_271b8f29a24e4984893a447106a90439

# block kernel 26
# arguments: ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_use_dense#44397 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_use_dense#44397, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_5df97d35a6e64e71879534a0854f33ae

# block kernel 27
# arguments: ##active_result#44391_use_dense#44397 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, ##active_result#44391_use_dense#44397, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7b0b7df91fb64f3fa5c3986fb39ec51b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v17,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 28
# arguments: #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#44388 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#44389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_merged#44389, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_cc099c7374a544d596481a81b6b94f3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= 0.0
        for v34 = 1:v20
            if !isequal(v2[v34],0.0)
                for v35 = 1:v19
                    v17[v35] += (ifelse(v0[v35],1,0) * v1[v35,v34] * v2[v34])
                end
            end
        end
        v18 .= 0.0
        for v36 = 1:v19
            v18[v36] <<Finch.initwrite(0.0)>>= ifelse(v0[v36],v17[v36],v3[v36])
        end
        return v4,v5,v6,v7,v8,v9,v0,v18,v10,v1,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 29
# arguments: ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#44388 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#44389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #active#44386, #active_result#44391, #new_rank_merged#44389, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_9c0c5eb7aaf64d1b8a3c0b3cac52726b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= 0.0
        for v34 = 1:v20
            if !isequal(v2[v34],0.0)
                for v35 = 1:v19
                    v17[v35] += (ifelse(v0[Finch.follow(v35)],1,0) * v1[v35,v34] * v2[v34])
                end
            end
        end
        v18 .= 0.0
        for v36 = 1:v19
            v18[v36] <<Finch.initwrite(0.0)>>= ifelse(v0[v36],v17[v36],v3[v36])
        end
        return v4,v5,v0,v6,v7,v8,v9,v18,v10,v1,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 30
# arguments: #new_rank_merged#44389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#44386_alt#44402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#44391_alt#44394 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#44390 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#44386 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#44391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#44385 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#44387 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#44376 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#44384 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#44386_alt#44402, ##active#44386_in_dense#44404, ##active_result#44391_alt#44394, ##active_result#44391_in_dense#44396, #G_nonfill#44390, #active#44386, #active_result#44391, #condition#44384, #new_rank#44376, #new_rank_last#44387, #weight_prev#44385, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = 1
        v21 = 1
        v33 = 1
    Finch.@finch_kernel function kernel_7e1e7db5648444c28b461683dc579bf9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v33)
        v16 .= 0.0
        for v34 = 1:v20
            v16[v34] <<Finch.initwrite(0.0)>>= v0[v34]
        end
        v17 .= 0.0
        for v35 = 1:v20
            v17[v35] <<Finch.initwrite(0.0)>>= (v0[v35] + v1[])
        end
        v18 .= 0.0
        for v36 = 1:v21
            v18[] += abs((v2[v36] - v17[v36]))
        end
        v2 .= 0.0
        for v37 = 1:v33
            v2[v37] <<Finch.initwrite(0.0)>>= v17[v37]
        end
        v3[] += 1
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= Finch.and((v3[] < v4[]),(v18[] > v5[]))
        return v6,v7,v8,v9,v10,v11,v12,v19,v17,v16,v13,v14,v15,v3,v4,v2,v1,v5
    end
end)

# block kernel 31
# arguments: ##active_result#44391_in_dense#44396 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#44391_in_alt#44401 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#44386_in_dense#44404, ##active_result#44391_in_alt#44401, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1cb144cee7f248cea21b831649e3dbc6(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 32
# arguments: ##active#44386_in_dense#44404 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#44386_in_alt#44409 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#44386_in_alt#44409, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b7bacde6c1cd4fb393f4f08ad5fa2ba6(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, fill(Float64(0.0), 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, fill(Bool(false), 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))

function pagerank(G, damping, tolerance, max_iter)
    local _init_arg_44378, rank, degree, _degree_44374, teleport, _rank_44375, rank_diff, iter, _condition_44384, weight, _weight_prev_44385, _init_arg_44393, _active_44386, new_rank, _new_rank_44376, _init_arg_44392, _new_rank_last_44387, _active_result_44391, _G_nonfill_44390, _init_arg_44395, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _init_arg_44403, __active_44386_alt_44402, __active_44386_in_dense_44404, _new_rank_new_44388, _new_rank_merged_44389, __active_44386_nnz_44407, __active_44386_use_dense_44405, __active_44386_to_sparse_44406, __active_44386_stored_44408, __active_result_44391_nnz_44399, __active_result_44391_use_dense_44397, __active_result_44391_to_sparse_44398, __active_result_44391_stored_44400, __active_result_44391_in_alt_44401, __active_44386_in_alt_44409
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_44378 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_44378, G, damping, max_iter, tolerance, ) = kernel_aeaa981a91a04cbc813a6a3d20d50449(G, damping, max_iter, tolerance, _init_arg_44378)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_44378[]))), Int(_init_arg_44378[])))
    _init_arg_44378 = glam_release!(_init_arg_44378, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    _degree_44374 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_44375 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_44384 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_44384, _degree_44374, _rank_44375, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_28a235d9298446e692630a3beee25b85(G, damping, rank, max_iter, tolerance, degree, _degree_44374, teleport, _rank_44375, rank_diff, iter, _condition_44384, finch_size(G, 0), finch_size(G, 1), finch_size(rank, 0), finch_size(degree, 0), finch_size(_degree_44374, 0), finch_size(_rank_44375, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_44384[]
        _condition_44384 = glam_release!(_condition_44384, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_44375, 0), ))
        _weight_prev_44385 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_44375, 0), ))
        _init_arg_44393 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_degree_44374, _init_arg_44393, _rank_44375, _weight_prev_44385, G, degree, iter, max_iter, teleport, tolerance, weight, ) = kernel_0c42fdbb03c34394893d8c691d9ec5d5(_rank_44375, _degree_44374, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_44385, _init_arg_44393, finch_size(_rank_44375, 0), finch_size(weight, 0))
        rank = glam_release!(rank, glam_args)
        _active_44386 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_44393[]))), Int(_init_arg_44393[])))
        _init_arg_44393 = glam_release!(_init_arg_44393, glam_args)
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_44376 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_44384 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_44392 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_44386, _condition_44384, _degree_44374, _init_arg_44392, _new_rank_44376, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_6db2e7ee83dc46fcaa4e37b180e8a999(G, weight, teleport, _rank_44375, iter, max_iter, tolerance, _active_44386, _degree_44374, _weight_prev_44385, degree, new_rank, _new_rank_44376, rank_diff, rank, _condition_44384, _init_arg_44392, finch_size(G, 0), finch_size(G, 1), finch_size(_rank_44375, 0), finch_size(new_rank, 0), finch_size(_new_rank_44376, 0))
        _rank_44375 = glam_release!(_rank_44375, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_44391 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_44392[]))), Int(_init_arg_44392[])))
        _init_arg_44392 = glam_release!(_init_arg_44392, glam_args)
        _G_nonfill_44390 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), finch_size(G, 1), ))
        _init_arg_44395 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_G_nonfill_44390, _active_44386, _condition_44384, _degree_44374, _init_arg_44395, _new_rank_44376, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_06cb3319cd054a0f926ea780b8a4b3b9(G, _active_result_44391, _active_44386, _condition_44384, _degree_44374, _new_rank_44376, _new_rank_last_44387, _weight_prev_44385, degree, iter, max_iter, rank, teleport, tolerance, _G_nonfill_44390, _init_arg_44395, finch_size(G, 0), finch_size(G, 1))
        _active_result_44391 = glam_release!(_active_result_44391, glam_args)
        __active_result_44391_alt_44394 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_44395[]))), Int(_init_arg_44395[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_44395[])), Finch.PlusOneVector(Int64[])))
        _init_arg_44395 = glam_release!(_init_arg_44395, glam_args)
        __active_result_44391_in_dense_44396 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_44403 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _condition_44384, _degree_44374, _init_arg_44403, _new_rank_44376, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_7c31560966dc44e8a80922f90a0574d3(_active_44386, __active_result_44391_alt_44394, _G_nonfill_44390, _condition_44384, _degree_44374, _new_rank_44376, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_44391_in_dense_44396, _init_arg_44403)
        _active_44386 = glam_release!(_active_44386, glam_args)
        __active_44386_alt_44402 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_44403[]))), Int(_init_arg_44403[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_44403[])), Finch.PlusOneVector(Int64[])))
        _init_arg_44403 = glam_release!(_init_arg_44403, glam_args)
        __active_44386_in_dense_44404 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _condition_44384, _degree_44374, _new_rank_44376, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_64b2aeb16d4642e7a039dd2cbcc846dd(__active_44386_alt_44402, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _condition_44384, _degree_44374, _new_rank_44376, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, __active_44386_in_dense_44404)
        while _condition_44384[]
            _condition_44384 = glam_release!(_condition_44384, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_44376, 0), ))
            _active_44386 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_44376, 0), ))
            _active_result_44391 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_44376, 0), ))
            _new_rank_new_44388 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_44376, 0), ))
            _new_rank_merged_44389 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_44376, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_44384 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(_new_rank_last_44387, glam_args)
            (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _condition_44384, _new_rank_44376, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_36f2cb91a101481c9301f9d9e700f36a(_new_rank_44376, _degree_44374, _weight_prev_44385, _G_nonfill_44390, G, _new_rank_last_44387, teleport, rank, iter, max_iter, tolerance, __active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, degree, weight, _active_44386, _active_result_44391, _new_rank_new_44388, _new_rank_merged_44389, rank_diff, _condition_44384, finch_size(_new_rank_44376, 0), finch_size(_weight_prev_44385, 0), finch_size(_G_nonfill_44390, 1), finch_size(G, 0), finch_size(rank, 0), finch_size(_active_44386, 0), finch_size(_active_result_44391, 0), finch_size(_new_rank_merged_44389, 0))
            _degree_44374 = glam_release!(_degree_44374, glam_args)
            _new_rank_new_44388 = glam_release!(_new_rank_new_44388, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
            weight = glam_release!(weight, glam_args)
            while _condition_44384[]
                _condition_44384 = glam_release!(_condition_44384, glam_args)
                weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_44376, 0), ))
                (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ef1f15069faa40ff8ff7e1d8e70a9db7(_new_rank_44376, degree, __active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, iter, max_iter, rank, teleport, tolerance, weight, finch_size(_new_rank_44376, 0))
                _new_rank_44376 = glam_release!(_new_rank_44376, glam_args)
                if __active_44386_in_dense_44404[]
                    __active_44386_in_dense_44404 = glam_release!(__active_44386_in_dense_44404, glam_args)
                    _active_44386 = glam_release!(_active_44386, glam_args)
                    _active_44386 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_44385, 0), ))
                    __active_44386_nnz_44407 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_44386_use_dense_44405 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_44386_to_sparse_44406 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__active_44386_alt_44402, __active_44386_to_sparse_44406, __active_44386_use_dense_44405, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_466b2b43120742a490c91309e46be6e1(_weight_prev_44385, weight, __active_44386_alt_44402, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_result_44391, _new_rank_last_44387, G, degree, iter, max_iter, rank, teleport, tolerance, _active_44386, __active_44386_nnz_44407, __active_44386_use_dense_44405, __active_44386_to_sparse_44406, finch_size(_weight_prev_44385, 0), finch_size(_active_44386, 0))
                    __active_44386_nnz_44407 = glam_release!(__active_44386_nnz_44407, glam_args)
                    if __active_44386_to_sparse_44406[]
                        __active_44386_to_sparse_44406 = glam_release!(__active_44386_to_sparse_44406, glam_args)
                        __active_44386_alt_44402 = glam_release!(__active_44386_alt_44402, glam_args)
                        __active_44386_alt_44402 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_44386, 0), ))
                        (__active_44386_alt_44402, __active_44386_use_dense_44405, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_b71c501cc6da454b8b94a91a32665823(_active_44386, __active_44386_use_dense_44405, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_44386_alt_44402, finch_size(_active_44386, 0))
                    else
                        __active_44386_to_sparse_44406 = glam_release!(__active_44386_to_sparse_44406, glam_args)
                    end
                else
                    __active_44386_in_dense_44404 = glam_release!(__active_44386_in_dense_44404, glam_args)
                    __active_44386_alt_44402 = glam_release!(__active_44386_alt_44402, glam_args)
                    __active_44386_alt_44402 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_weight_prev_44385, 0), ))
                    (__active_44386_alt_44402, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_9c562c4fb4ee4e8cb8e4df5a5f6d3870(_weight_prev_44385, weight, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, G, degree, iter, max_iter, rank, teleport, tolerance, __active_44386_alt_44402, finch_size(_weight_prev_44385, 0))
                    __active_44386_stored_44408 = glam_dimension_size(__active_44386_alt_44402, 0)
                    __active_44386_use_dense_44405 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__active_44386_alt_44402, __active_44386_use_dense_44405, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_6a63e01d16b9416ea7f63a9ef034238c(__active_44386_stored_44408, __active_44386_alt_44402, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_44386_use_dense_44405)
                    __active_44386_stored_44408 = glam_release!(__active_44386_stored_44408, glam_args)
                    if __active_44386_use_dense_44405[]
                        _active_44386 = glam_release!(_active_44386, glam_args)
                        _active_44386 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_44386_alt_44402, 0), ))
                        (__active_44386_alt_44402, __active_44386_use_dense_44405, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_cfc42d4329fd40fab7bbf68999987ff1(__active_44386_alt_44402, __active_44386_use_dense_44405, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_44386, finch_size(__active_44386_alt_44402, 0))
                    end
                end
                __active_44386_in_dense_44404 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_44386_use_dense_44405, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_dddf3bbb0a944e1fa1d52f526d2864e2(__active_44386_use_dense_44405, __active_44386_alt_44402, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_44386_in_dense_44404)
                if __active_44386_use_dense_44405[]
                    __active_44386_use_dense_44405 = glam_release!(__active_44386_use_dense_44405, glam_args)
                    (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_83509555e865465184f14758804f0bd8(_active_44386, weight, _weight_prev_44385, __active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_result_44391, _new_rank_last_44387, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_44386, 0))
                    if __active_result_44391_in_dense_44396[]
                        __active_result_44391_in_dense_44396 = glam_release!(__active_result_44391_in_dense_44396, glam_args)
                        _active_result_44391 = glam_release!(_active_result_44391, glam_args)
                        _active_result_44391 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_nonfill_44390, 1), ))
                        __active_result_44391_nnz_44399 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_44391_use_dense_44397 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_44391_to_sparse_44398 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_to_sparse_44398, __active_result_44391_use_dense_44397, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ba3f41ac72e94cb3ac684cb904d605f5(_active_44386, _G_nonfill_44390, __active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_44391, __active_result_44391_nnz_44399, __active_result_44391_use_dense_44397, __active_result_44391_to_sparse_44398, finch_size(_active_44386, 0), finch_size(_G_nonfill_44390, 1), finch_size(_active_result_44391, 0))
                        __active_result_44391_nnz_44399 = glam_release!(__active_result_44391_nnz_44399, glam_args)
                        if __active_result_44391_to_sparse_44398[]
                            __active_result_44391_to_sparse_44398 = glam_release!(__active_result_44391_to_sparse_44398, glam_args)
                            __active_result_44391_alt_44394 = glam_release!(__active_result_44391_alt_44394, glam_args)
                            __active_result_44391_alt_44394 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_44391, 0), ))
                            (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_use_dense_44397, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ef4d7b8bcc1d4c938e16f185fd7af375(_active_result_44391, __active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_use_dense_44397, _G_nonfill_44390, _active_44386, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_44391_alt_44394, finch_size(_active_result_44391, 0))
                        else
                            __active_result_44391_to_sparse_44398 = glam_release!(__active_result_44391_to_sparse_44398, glam_args)
                        end
                    else
                        __active_result_44391_in_dense_44396 = glam_release!(__active_result_44391_in_dense_44396, glam_args)
                        __active_result_44391_alt_44394 = glam_release!(__active_result_44391_alt_44394, glam_args)
                        __active_result_44391_alt_44394 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_nonfill_44390, 1), ))
                        (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_736ab038be6842bdb312196aa04a239c(_active_44386, _G_nonfill_44390, __active_44386_alt_44402, __active_44386_in_dense_44404, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_44391_alt_44394, finch_size(_active_44386, 0), finch_size(_G_nonfill_44390, 1))
                        __active_result_44391_stored_44400 = glam_dimension_size(__active_result_44391_alt_44394, 0)
                        __active_result_44391_use_dense_44397 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_use_dense_44397, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_271b8f29a24e4984893a447106a90439(__active_result_44391_stored_44400, __active_result_44391_alt_44394, __active_44386_alt_44402, __active_44386_in_dense_44404, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_44391_use_dense_44397)
                        __active_result_44391_stored_44400 = glam_release!(__active_result_44391_stored_44400, glam_args)
                        if __active_result_44391_use_dense_44397[]
                            _active_result_44391 = glam_release!(_active_result_44391, glam_args)
                            _active_result_44391 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_result_44391_alt_44394, 0), ))
                            (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_use_dense_44397, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5df97d35a6e64e71879534a0854f33ae(__active_result_44391_alt_44394, __active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_use_dense_44397, _G_nonfill_44390, _active_44386, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_44391, finch_size(__active_result_44391_alt_44394, 0))
                        end
                    end
                else
                    __active_44386_use_dense_44405 = glam_release!(__active_44386_use_dense_44405, glam_args)
                    (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ace49460bd704ed984c66aab181b063b(__active_44386_alt_44402, weight, _weight_prev_44385, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_44386_alt_44402, 0))
                    if __active_result_44391_in_dense_44396[]
                        __active_result_44391_in_dense_44396 = glam_release!(__active_result_44391_in_dense_44396, glam_args)
                        _active_result_44391 = glam_release!(_active_result_44391, glam_args)
                        _active_result_44391 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_nonfill_44390, 1), ))
                        __active_result_44391_nnz_44399 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_44391_use_dense_44397 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_44391_to_sparse_44398 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_to_sparse_44398, __active_result_44391_use_dense_44397, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_a128c2fb2bad45b4aaf06ed7f7df15ca(__active_44386_alt_44402, _G_nonfill_44390, __active_44386_in_dense_44404, __active_result_44391_alt_44394, _active_44386, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_44391, __active_result_44391_nnz_44399, __active_result_44391_use_dense_44397, __active_result_44391_to_sparse_44398, finch_size(__active_44386_alt_44402, 0), finch_size(_G_nonfill_44390, 1), finch_size(_active_result_44391, 0))
                        __active_result_44391_nnz_44399 = glam_release!(__active_result_44391_nnz_44399, glam_args)
                        if __active_result_44391_to_sparse_44398[]
                            __active_result_44391_to_sparse_44398 = glam_release!(__active_result_44391_to_sparse_44398, glam_args)
                            __active_result_44391_alt_44394 = glam_release!(__active_result_44391_alt_44394, glam_args)
                            __active_result_44391_alt_44394 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_44391, 0), ))
                            (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_use_dense_44397, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ef4d7b8bcc1d4c938e16f185fd7af375(_active_result_44391, __active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_use_dense_44397, _G_nonfill_44390, _active_44386, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_44391_alt_44394, finch_size(_active_result_44391, 0))
                        else
                            __active_result_44391_to_sparse_44398 = glam_release!(__active_result_44391_to_sparse_44398, glam_args)
                        end
                    else
                        __active_result_44391_in_dense_44396 = glam_release!(__active_result_44391_in_dense_44396, glam_args)
                        __active_result_44391_alt_44394 = glam_release!(__active_result_44391_alt_44394, glam_args)
                        __active_result_44391_alt_44394 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_nonfill_44390, 1), ))
                        (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d9ea07b096104ff4961ef965448183bf(__active_44386_alt_44402, _G_nonfill_44390, __active_44386_in_dense_44404, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_44391_alt_44394, finch_size(__active_44386_alt_44402, 0), finch_size(_G_nonfill_44390, 1))
                        __active_result_44391_stored_44400 = glam_dimension_size(__active_result_44391_alt_44394, 0)
                        __active_result_44391_use_dense_44397 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_use_dense_44397, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_271b8f29a24e4984893a447106a90439(__active_result_44391_stored_44400, __active_result_44391_alt_44394, __active_44386_alt_44402, __active_44386_in_dense_44404, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_44391_use_dense_44397)
                        __active_result_44391_stored_44400 = glam_release!(__active_result_44391_stored_44400, glam_args)
                        if __active_result_44391_use_dense_44397[]
                            _active_result_44391 = glam_release!(_active_result_44391, glam_args)
                            _active_result_44391 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_result_44391_alt_44394, 0), ))
                            (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_use_dense_44397, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5df97d35a6e64e71879534a0854f33ae(__active_result_44391_alt_44394, __active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_use_dense_44397, _G_nonfill_44390, _active_44386, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_44391, finch_size(__active_result_44391_alt_44394, 0))
                        end
                    end
                end
                __active_result_44391_in_dense_44396 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, __active_result_44391_use_dense_44397, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_7b0b7df91fb64f3fa5c3986fb39ec51b(__active_result_44391_use_dense_44397, __active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_44391_in_dense_44396)
                if __active_result_44391_use_dense_44397[]
                    __active_result_44391_use_dense_44397 = glam_release!(__active_result_44391_use_dense_44397, glam_args)
                    _new_rank_new_44388 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_44391, 0), ))
                    _new_rank_merged_44389 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_44391, 0), ))
                    (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_merged_44389, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_cc099c7374a544d596481a81b6b94f3f(_active_result_44391, G, weight, _new_rank_last_44387, __active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _weight_prev_44385, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_44388, _new_rank_merged_44389, finch_size(_active_result_44391, 0), finch_size(G, 0))
                    _new_rank_last_44387 = glam_release!(_new_rank_last_44387, glam_args)
                    _new_rank_new_44388 = glam_release!(_new_rank_new_44388, glam_args)
                    weight = glam_release!(weight, glam_args)
                else
                    __active_result_44391_use_dense_44397 = glam_release!(__active_result_44391_use_dense_44397, glam_args)
                    _new_rank_new_44388 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_44391_alt_44394, 0), ))
                    _new_rank_merged_44389 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_44391_alt_44394, 0), ))
                    (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _new_rank_merged_44389, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_9c0c5eb7aaf64d1b8a3c0b3cac52726b(__active_result_44391_alt_44394, G, weight, _new_rank_last_44387, __active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _weight_prev_44385, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_44388, _new_rank_merged_44389, finch_size(__active_result_44391_alt_44394, 0), finch_size(G, 0))
                    _new_rank_last_44387 = glam_release!(_new_rank_last_44387, glam_args)
                    _new_rank_new_44388 = glam_release!(_new_rank_new_44388, glam_args)
                    weight = glam_release!(weight, glam_args)
                end
                _new_rank_last_44387 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_44389, 0), ))
                _new_rank_44376 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_44389, 0), ))
                rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _condition_44384 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _condition_44384, _new_rank_44376, _new_rank_last_44387, _weight_prev_44385, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_7e1e7db5648444c28b461683dc579bf9(_new_rank_merged_44389, teleport, rank, iter, max_iter, tolerance, __active_44386_alt_44402, __active_44386_in_dense_44404, __active_result_44391_alt_44394, __active_result_44391_in_dense_44396, _G_nonfill_44390, _active_44386, _active_result_44391, _weight_prev_44385, G, degree, _new_rank_last_44387, _new_rank_44376, rank_diff, _condition_44384, finch_size(_new_rank_merged_44389, 0), finch_size(rank, 0), finch_size(_new_rank_44376, 0))
                _new_rank_merged_44389 = glam_release!(_new_rank_merged_44389, glam_args)
                rank_diff = glam_release!(rank_diff, glam_args)
            end
            _condition_44384 = glam_release!(_condition_44384, glam_args)
            break
        end
        _condition_44384 = glam_release!(_condition_44384, glam_args)
        __active_result_44391_in_alt_44401 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_44386_in_dense_44404, __active_result_44391_in_alt_44401, rank, ) = kernel_1cb144cee7f248cea21b831649e3dbc6(__active_result_44391_in_dense_44396, __active_44386_in_dense_44404, rank, __active_result_44391_in_alt_44401)
        __active_44386_alt_44402 = glam_release!(__active_44386_alt_44402, glam_args)
        __active_result_44391_alt_44394 = glam_release!(__active_result_44391_alt_44394, glam_args)
        __active_result_44391_in_dense_44396 = glam_release!(__active_result_44391_in_dense_44396, glam_args)
        _G_nonfill_44390 = glam_release!(_G_nonfill_44390, glam_args)
        _active_44386 = glam_release!(_active_44386, glam_args)
        _active_result_44391 = glam_release!(_active_result_44391, glam_args)
        _degree_44374 = glam_release!(_degree_44374, glam_args)
        _new_rank_44376 = glam_release!(_new_rank_44376, glam_args)
        _new_rank_last_44387 = glam_release!(_new_rank_last_44387, glam_args)
        _weight_prev_44385 = glam_release!(_weight_prev_44385, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_44391_in_alt_44401[]
            __active_result_44391_in_alt_44401 = glam_release!(__active_result_44391_in_alt_44401, glam_args)
        else
            __active_result_44391_in_alt_44401 = glam_release!(__active_result_44391_in_alt_44401, glam_args)
        end
        __active_44386_in_alt_44409 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_44386_in_alt_44409, rank, ) = kernel_b7bacde6c1cd4fb393f4f08ad5fa2ba6(__active_44386_in_dense_44404, rank, __active_44386_in_alt_44409)
        __active_44386_in_dense_44404 = glam_release!(__active_44386_in_dense_44404, glam_args)
        if __active_44386_in_alt_44409[]
            __active_44386_in_alt_44409 = glam_release!(__active_44386_in_alt_44409, glam_args)
        else
            __active_44386_in_alt_44409 = glam_release!(__active_44386_in_alt_44409, glam_args)
        end
        break
    end
    _condition_44384 = glam_release!(_condition_44384, glam_args)
    return (rank, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = pagerank(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
