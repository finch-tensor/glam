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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#45923 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#45923, G, damping, max_iter, tolerance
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#45919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#45920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#45929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#45929, #degree#45919, #rank#45920, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #rank#45920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#45919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#45938 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #degree#45919, #init_arg#45938, #rank#45920, #weight_prev#45930, G, degree, iter, max_iter, teleport, tolerance, weight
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#45920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#45919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#45921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#45929 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#45937 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#45931, #condition#45929, #degree#45919, #init_arg#45937, #new_rank#45921, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#45929 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#45919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#45921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#45940 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_nonfill#45935, #active#45931, #condition#45929, #degree#45919, #init_arg#45940, #new_rank#45921, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#45929 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#45919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#45921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#45948 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_nonfill#45935, #condition#45929, #degree#45919, #init_arg#45948, #new_rank#45921, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#45929 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#45919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#45921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_nonfill#45935, #condition#45929, #degree#45919, #new_rank#45921, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #new_rank#45921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#45919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#45933 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#45934 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#45929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_nonfill#45935, #active#45931, #active_result#45936, #condition#45929, #new_rank#45921, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #new_rank#45921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = 1
    Finch.@finch_kernel function kernel_5b6df2f52f25444db1021677ae593879(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0.0
        for v38 = 1:v22
            v21[v38] <<Finch.initwrite(0.0)>>= (v0[v38] / v1[v38])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 9
# arguments: #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#45931_nnz#45952 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#45931_use_dense#45950 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#45931_to_sparse#45951 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_to_sparse#45951, ##active#45931_use_dense#45950, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_d1377ab19d6c4c4c9b3a425ec8116993(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v37)
        v19 .= false
        for v38 = 1:v23
            v19[v38] <<Finch.initwrite(false)>>= (abs((v0[v38] - v1[v38])) > (0.0001 * abs(v0[v38])))
        end
        v20 .= 0
        for v39 = 1:v37
            v20[] += !isequal(v19[v39],false)
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > (0.1 * finch_size(v19,0)))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !(v21[])
        return v2,v3,v4,v22,v21,v5,v6,v7,v8,v9,v19,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v1
    end
end)

# block kernel 10
# arguments: #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_use_dense#45950 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_use_dense#45950, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_d19f291cc14e4b318d08a406fef9b90d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v36 = 1:v21
            if !isequal(v0[v36],false)
                v20[v36] <<Finch.initwrite(false)>>= v0[v36]
            end
        end
        return v1,v2,v20,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 11
# arguments: #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
    Finch.@finch_kernel function kernel_fbef412274f24dfeb8be8ce8c1e76743(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19 .= false
        for v35 = 1:v20
            if !isequal((abs((v0[v35] - v1[v35])) > (0.0001 * abs(v0[v35]))),false)
                v19[v35] <<Finch.initwrite(false)>>= (abs((v0[v35] - v1[v35])) > (0.0001 * abs(v0[v35])))
            end
        end
        return v2,v3,v19,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18,v1
    end
end)

# block kernel 12
# arguments: ##active#45931_stored#45953 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#45931_use_dense#45950 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_use_dense#45950, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ef881b8fe6c54f95ab8f9f281ea9e9a0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v1,v21,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 13
# arguments: ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_use_dense#45950 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_use_dense#45950, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_9f86c5dbe8c34f51b3343295c1689ec9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v36 = 1:v21
            v20[v36] <<Finch.initwrite(false)>>= v0[v36]
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 14
# arguments: ##active#45931_use_dense#45950 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active#45931_use_dense#45950, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0b315742d59f4ccfa325ef18dd4e3613(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v21,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 15
# arguments: #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = 1
    Finch.@finch_kernel function kernel_8fc96b259f7949b3ba1ab705862aa363(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v36 = 1:v21
            if v0[v36]
                v2[v36] := v1[v36]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v2,v14,v15,v16,v17,v18,v19,v20,v1
    end
end)

# block kernel 16
# arguments: #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_nnz#45944 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#45936_use_dense#45942 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_to_sparse#45943 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_to_sparse#45943, ##active_result#45936_use_dense#45942, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v25 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_7825029f5358467697aba2a403231be2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v37)
        v19 .= false
        for v38 = 1:v23
            if !isequal(v0[v38],false)
                for v39 = 1:v25
                    v19[v39] |= Finch.and(v0[v38],v1[v39,v38])
                end
            end
        end
        v20 .= 0
        for v40 = 1:v37
            v20[] += !isequal(v19[v40],false)
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > (0.1 * finch_size(v19,0)))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !(v21[])
        return v2,v3,v4,v5,v6,v22,v21,v7,v1,v8,v0,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 17
# arguments: #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_use_dense#45942 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_use_dense#45942, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_65ccaed81f804ec395325bf6428f676b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v36 = 1:v21
            if !isequal(v0[v36],false)
                v20[v36] <<Finch.initwrite(false)>>= v0[v36]
            end
        end
        return v1,v2,v3,v4,v20,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 18
# arguments: #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_7a9de4e435734decb9e6225099eefbc2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v19 .= false
        for v35 = 1:v20
            if !isequal(v0[v35],false)
                for v36 = 1:v22
                    if !isequal(Finch.and(v0[v35],v1[v36,v35]),false)
                        v19[v36] |= Finch.and(v0[v35],v1[v36,v35])
                    end
                end
            end
        end
        return v2,v3,v4,v5,v19,v6,v1,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 19
# arguments: ##active_result#45936_stored#45945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#45936_use_dense#45942 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_use_dense#45942, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ae5801b5643c4ec986cfc9cca8c2f679(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v1,v21,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 20
# arguments: ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_use_dense#45942 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_use_dense#45942, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_bb3c1280d0344a2e872093af274340eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v36 = 1:v21
            v20[v36] <<Finch.initwrite(false)>>= v0[v36]
        end
        return v1,v2,v3,v4,v0,v5,v6,v7,v8,v9,v20,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 21
# arguments: ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = 1
    Finch.@finch_kernel function kernel_3eb1a1059e1e414ea8def441a700e387(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v36 = 1:v21
            if v0[v36]
                v2[v36] := v1[v36]
            end
        end
        return v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v2,v14,v15,v16,v17,v18,v19,v20,v1
    end
end)

# block kernel 22
# arguments: ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_nnz#45944 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#45936_use_dense#45942 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_to_sparse#45943 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_to_sparse#45943, ##active_result#45936_use_dense#45942, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = 1
        v25 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_a51309ad053f4895b5a685330da02233(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v37)
        v19 .= false
        for v38 = 1:v23
            if !isequal(v0[v38],false)
                for v39 = 1:v25
                    v19[v39] |= Finch.and(v0[v38],v1[v39,v38])
                end
            end
        end
        v20 .= 0
        for v40 = 1:v37
            v20[] += !isequal(v19[v40],false)
        end
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v20[] > (0.1 * finch_size(v19,0)))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !(v21[])
        return v2,v3,v0,v4,v5,v22,v21,v6,v1,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 23
# arguments: #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_use_dense#45942 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_use_dense#45942, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_65ccaed81f804ec395325bf6428f676b

# block kernel 24
# arguments: ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_4c1d11b7ea70477195b706e5753c688f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v19 .= false
        for v35 = 1:v20
            if !isequal(v0[v35],false)
                for v36 = 1:v22
                    if !isequal(Finch.and(v0[v35],v1[v36,v35]),false)
                        v19[v36] |= Finch.and(v0[v35],v1[v36,v35])
                    end
                end
            end
        end
        return v2,v3,v0,v4,v19,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 25
# arguments: ##active_result#45936_stored#45945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#45936_use_dense#45942 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_use_dense#45942, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_ae5801b5643c4ec986cfc9cca8c2f679

# block kernel 26
# arguments: ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_use_dense#45942 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_use_dense#45942, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_bb3c1280d0344a2e872093af274340eb

# block kernel 27
# arguments: ##active_result#45936_use_dense#45942 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, ##active_result#45936_use_dense#45942, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_92b15bfb0b544b53bfa8de2161c03437(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v21,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 28
# arguments: #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#45958 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#45959 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#45960 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #push_pull_condition#45960, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5cba1eccccc247469d13bd6ef635ef66(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        v21[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v0,0),finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1))
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v4,0),finch_size(v3,0)),1) * max(min(finch_size(v0,0),v5[]),1))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= (v21[] <= v22[])
        return v2,v6,v7,v8,v9,v10,v1,v11,v5,v12,v0,v13,v23,v14,v4,v15,v16,v17,v18,v19,v20,v3
    end
end)

# block kernel 29
# arguments: #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#45933 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#47631 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #new_rank_new#45933, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.ShortCircuitScalar{0.0, Float64}()
        v23 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_5c05aacb602d4bc1b8b48034eb409fa6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
        v21 .= 0.0
        for v39 = 1:v23
            if !isequal(v0[v39],false)
                v22 .= 0.0
                for v40 = 1:v25
                    v22[] += (ifelse(v0[v39],1,0) * v1[v40,v39] * v2[v40])
                end
                v21[v39] += v22[]
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v9,v10,v11,v0,v12,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 30
# arguments: #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#45933 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #new_rank_new#45933, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_cb834542e8974bf19390184ff1f083c0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        for v38 = 1:v23
            if !isequal(v2[v38],0.0)
                for v39 = 1:v22
                    v21[v39] += (ifelse(v0[v39],1,0) * v1[v39,v38] * v2[v38])
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v21,v14,v1,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 31
# arguments: #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#45933 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#45934 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_merged#45934, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = 1
    Finch.@finch_kernel function kernel_a7dd6d08aa664782bf1ef5fbc3bf8049(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0.0
        for v38 = 1:v22
            v21[v38] <<Finch.initwrite(0.0)>>= ifelse(v0[v38],v1[v38],v2[v38])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 32
# arguments: ###active_result#45936_alt#45939_stored#45962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#45965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#45966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#45967 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #push_pull_condition#45967, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aad6e0f069d14f2190b0a3729ef0799e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= 0.0
        v22[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1))
        v23 .= 0.0
        v23[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v4,0),finch_size(v3,0)),1) * max(min(v0[],v5[]),1))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= (v22[] <= v23[])
        return v6,v2,v7,v8,v9,v10,v1,v11,v5,v12,v13,v14,v24,v15,v4,v16,v17,v18,v19,v20,v21,v3
    end
end)

# block kernel 33
# arguments: ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#45933 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#47884 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #new_rank_new#45933, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.ShortCircuitScalar{0.0, Float64}()
        v23 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_83b38c3e0c774ff285f7cb52ca3c7a34(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
        v21 .= 0.0
        for v39 = 1:v23
            if !isequal(v0[v39],false)
                v22 .= 0.0
                for v40 = 1:v25
                    v22[] += (ifelse(v0[v39],1,0) * v1[v40,v39] * v2[v40])
                end
                v21[v39] += v22[]
            end
        end
        return v3,v4,v5,v6,v0,v7,v1,v8,v9,v10,v11,v12,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 34
# arguments: ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#45933 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_last#45932, #new_rank_new#45933, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_ae073f0de9ff4e0e97fd6cbb1b40b964(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0.0
        for v38 = 1:v23
            if !isequal(v2[v38],0.0)
                for v39 = 1:v22
                    v21[v39] += (ifelse(v0[Finch.follow(v39)],1,0) * v1[v39,v38] * v2[v38])
                end
            end
        end
        return v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v21,v14,v1,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 35
# arguments: ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_new#45933 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#45934 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #new_rank_merged#45934, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = 1
    Finch.@finch_kernel function kernel_65462a4e1a64430485f77b7c832d04ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0.0
        for v38 = 1:v22
            v21[v38] <<Finch.initwrite(0.0)>>= ifelse(v0[v38],v1[v38],v2[v38])
        end
        return v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 36
# arguments: #new_rank_merged#45934 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45955_stored#45956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#45961_stored#45963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#45931_alt#45947 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#45936_alt#45939 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#45955 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#45935 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#45957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#45931 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#45936 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#45930 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#45932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#45921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#45929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#45955_stored#45956, ##G_T#45961_stored#45963, ##active#45931_alt#45947, ##active#45931_in_dense#45949, ##active_result#45936_alt#45939, ##active_result#45936_in_dense#45941, #G_T#45955, #G_nonfill#45935, #G_stored#45957, #active#45931, #active_result#45936, #condition#45929, #new_rank#45921, #new_rank_last#45932, #weight_prev#45930, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = 1
        v25 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_dbc77b58729f49158cdc143caa45b6be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v39)
        v20 .= 0.0
        for v40 = 1:v24
            v20[v40] <<Finch.initwrite(0.0)>>= v0[v40]
        end
        v21 .= 0.0
        for v41 = 1:v24
            v21[v41] <<Finch.initwrite(0.0)>>= (v0[v41] + v1[])
        end
        v22 .= 0.0
        for v42 = 1:v25
            v22[] += abs((v2[v42] - v21[v42]))
        end
        v2 .= 0.0
        for v43 = 1:v39
            v2[v43] <<Finch.initwrite(0.0)>>= v21[v43]
        end
        v3[] += 1
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= Finch.and((v3[] < v4[]),(v22[] > v5[]))
        return v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v23,v21,v20,v17,v18,v19,v3,v4,v2,v1,v5
    end
end)

# block kernel 37
# arguments: ##active_result#45936_in_dense#45941 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#45936_in_alt#45946 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#45931_in_dense#45949, ##active_result#45936_in_alt#45946, rank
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

# block kernel 38
# arguments: ##active#45931_in_dense#45949 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#45931_in_alt#45954 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#45931_in_alt#45954, rank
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
    local _init_arg_45923, rank, degree, _degree_45919, teleport, _rank_45920, rank_diff, iter, _condition_45929, weight, _weight_prev_45930, _init_arg_45938, _active_45931, new_rank, _new_rank_45921, _init_arg_45937, _new_rank_last_45932, _active_result_45936, _G_nonfill_45935, _init_arg_45940, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _init_arg_45948, __active_45931_alt_45947, __active_45931_in_dense_45949, _new_rank_new_45933, _new_rank_merged_45934, _G_T_45955, _G_stored_45957, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_nnz_45952, __active_45931_use_dense_45950, __active_45931_to_sparse_45951, __active_45931_stored_45953, __active_result_45936_nnz_45944, __active_result_45936_use_dense_45942, __active_result_45936_to_sparse_45943, __active_result_45936_stored_45945, _push_pull_cost_45958, _push_pull_cost_45959, _push_pull_condition_45960, _short_circuit_47631, ___active_result_45936_alt_45939_stored_45962, _push_pull_cost_45965, _push_pull_cost_45966, _push_pull_condition_45967, _short_circuit_47884, __active_result_45936_in_alt_45946, __active_45931_in_alt_45954
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_45923 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_45923, G, damping, max_iter, tolerance, ) = kernel_aeaa981a91a04cbc813a6a3d20d50449(G, damping, max_iter, tolerance, _init_arg_45923)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_45923[]))), Int(_init_arg_45923[])))
    _init_arg_45923 = glam_release!(_init_arg_45923, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    _degree_45919 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_45920 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_45929 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_45929, _degree_45919, _rank_45920, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_28a235d9298446e692630a3beee25b85(G, damping, rank, max_iter, tolerance, degree, _degree_45919, teleport, _rank_45920, rank_diff, iter, _condition_45929, finch_size(G, 0), finch_size(G, 1), finch_size(rank, 0), finch_size(degree, 0), finch_size(_degree_45919, 0), finch_size(_rank_45920, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_45929[]
        _condition_45929 = glam_release!(_condition_45929, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_45920, 0), ))
        _weight_prev_45930 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_45920, 0), ))
        _init_arg_45938 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_degree_45919, _init_arg_45938, _rank_45920, _weight_prev_45930, G, degree, iter, max_iter, teleport, tolerance, weight, ) = kernel_0c42fdbb03c34394893d8c691d9ec5d5(_rank_45920, _degree_45919, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_45930, _init_arg_45938, finch_size(_rank_45920, 0), finch_size(weight, 0))
        rank = glam_release!(rank, glam_args)
        _active_45931 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_45938[]))), Int(_init_arg_45938[])))
        _init_arg_45938 = glam_release!(_init_arg_45938, glam_args)
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_45921 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_45929 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_45937 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_45931, _condition_45929, _degree_45919, _init_arg_45937, _new_rank_45921, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_6db2e7ee83dc46fcaa4e37b180e8a999(G, weight, teleport, _rank_45920, iter, max_iter, tolerance, _active_45931, _degree_45919, _weight_prev_45930, degree, new_rank, _new_rank_45921, rank_diff, rank, _condition_45929, _init_arg_45937, finch_size(G, 0), finch_size(G, 1), finch_size(_rank_45920, 0), finch_size(new_rank, 0), finch_size(_new_rank_45921, 0))
        _rank_45920 = glam_release!(_rank_45920, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_45936 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_45937[]))), Int(_init_arg_45937[])))
        _init_arg_45937 = glam_release!(_init_arg_45937, glam_args)
        _G_nonfill_45935 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), finch_size(G, 1), ))
        _init_arg_45940 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_G_nonfill_45935, _active_45931, _condition_45929, _degree_45919, _init_arg_45940, _new_rank_45921, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_06cb3319cd054a0f926ea780b8a4b3b9(G, _active_result_45936, _active_45931, _condition_45929, _degree_45919, _new_rank_45921, _new_rank_last_45932, _weight_prev_45930, degree, iter, max_iter, rank, teleport, tolerance, _G_nonfill_45935, _init_arg_45940, finch_size(G, 0), finch_size(G, 1))
        _active_result_45936 = glam_release!(_active_result_45936, glam_args)
        __active_result_45936_alt_45939 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_45940[]))), Int(_init_arg_45940[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_45940[])), Finch.PlusOneVector(Int64[])))
        _init_arg_45940 = glam_release!(_init_arg_45940, glam_args)
        __active_result_45936_in_dense_45941 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_45948 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_nonfill_45935, _condition_45929, _degree_45919, _init_arg_45948, _new_rank_45921, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_7c31560966dc44e8a80922f90a0574d3(_active_45931, __active_result_45936_alt_45939, _G_nonfill_45935, _condition_45929, _degree_45919, _new_rank_45921, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_45936_in_dense_45941, _init_arg_45948)
        _active_45931 = glam_release!(_active_45931, glam_args)
        __active_45931_alt_45947 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_45948[]))), Int(_init_arg_45948[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_45948[])), Finch.PlusOneVector(Int64[])))
        _init_arg_45948 = glam_release!(_init_arg_45948, glam_args)
        __active_45931_in_dense_45949 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_nonfill_45935, _condition_45929, _degree_45919, _new_rank_45921, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_64b2aeb16d4642e7a039dd2cbcc846dd(__active_45931_alt_45947, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_nonfill_45935, _condition_45929, _degree_45919, _new_rank_45921, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, __active_45931_in_dense_45949)
        while _condition_45929[]
            _condition_45929 = glam_release!(_condition_45929, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_45921, 0), ))
            _active_45931 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_45921, 0), ))
            _active_result_45936 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_45921, 0), ))
            _new_rank_new_45933 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_45921, 0), ))
            _new_rank_merged_45934 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_45921, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_45929 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(_new_rank_last_45932, glam_args)
            (__active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_nonfill_45935, _active_45931, _active_result_45936, _condition_45929, _new_rank_45921, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_36f2cb91a101481c9301f9d9e700f36a(_new_rank_45921, _degree_45919, _weight_prev_45930, _G_nonfill_45935, G, _new_rank_last_45932, teleport, rank, iter, max_iter, tolerance, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, degree, weight, _active_45931, _active_result_45936, _new_rank_new_45933, _new_rank_merged_45934, rank_diff, _condition_45929, finch_size(_new_rank_45921, 0), finch_size(_weight_prev_45930, 0), finch_size(_G_nonfill_45935, 1), finch_size(G, 0), finch_size(rank, 0), finch_size(_active_45931, 0), finch_size(_active_result_45936, 0), finch_size(_new_rank_merged_45934, 0))
            _degree_45919 = glam_release!(_degree_45919, glam_args)
            _new_rank_new_45933 = glam_release!(_new_rank_new_45933, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
            weight = glam_release!(weight, glam_args)
            _G_T_45955 = glam_transpose(G, (1, 0,))
            _G_stored_45957 = glam_dimension_size(G, 1)
            __G_T_45955_stored_45956 = glam_dimension_size(_G_T_45955, 1)
            __G_T_45961_stored_45963 = glam_dimension_size(_G_T_45955, 1)
            while _condition_45929[]
                _condition_45929 = glam_release!(_condition_45929, glam_args)
                weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_45921, 0), ))
                (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5b6df2f52f25444db1021677ae593879(_new_rank_45921, degree, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, iter, max_iter, rank, teleport, tolerance, weight, finch_size(_new_rank_45921, 0))
                _new_rank_45921 = glam_release!(_new_rank_45921, glam_args)
                if __active_45931_in_dense_45949[]
                    __active_45931_in_dense_45949 = glam_release!(__active_45931_in_dense_45949, glam_args)
                    _active_45931 = glam_release!(_active_45931, glam_args)
                    _active_45931 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_45930, 0), ))
                    __active_45931_nnz_45952 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_45931_use_dense_45950 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_45931_to_sparse_45951 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_to_sparse_45951, __active_45931_use_dense_45950, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d1377ab19d6c4c4c9b3a425ec8116993(_weight_prev_45930, weight, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_result_45936, _new_rank_last_45932, G, degree, iter, max_iter, rank, teleport, tolerance, _active_45931, __active_45931_nnz_45952, __active_45931_use_dense_45950, __active_45931_to_sparse_45951, finch_size(_weight_prev_45930, 0), finch_size(_active_45931, 0))
                    __active_45931_nnz_45952 = glam_release!(__active_45931_nnz_45952, glam_args)
                    if __active_45931_to_sparse_45951[]
                        __active_45931_to_sparse_45951 = glam_release!(__active_45931_to_sparse_45951, glam_args)
                        __active_45931_alt_45947 = glam_release!(__active_45931_alt_45947, glam_args)
                        __active_45931_alt_45947 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_45931, 0), ))
                        (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_use_dense_45950, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d19f291cc14e4b318d08a406fef9b90d(_active_45931, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_use_dense_45950, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_45931_alt_45947, finch_size(_active_45931, 0))
                    else
                        __active_45931_to_sparse_45951 = glam_release!(__active_45931_to_sparse_45951, glam_args)
                    end
                else
                    __active_45931_in_dense_45949 = glam_release!(__active_45931_in_dense_45949, glam_args)
                    __active_45931_alt_45947 = glam_release!(__active_45931_alt_45947, glam_args)
                    __active_45931_alt_45947 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_weight_prev_45930, 0), ))
                    (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_fbef412274f24dfeb8be8ce8c1e76743(_weight_prev_45930, weight, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, G, degree, iter, max_iter, rank, teleport, tolerance, __active_45931_alt_45947, finch_size(_weight_prev_45930, 0))
                    __active_45931_stored_45953 = glam_dimension_size(__active_45931_alt_45947, 0)
                    __active_45931_use_dense_45950 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_use_dense_45950, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ef881b8fe6c54f95ab8f9f281ea9e9a0(__active_45931_stored_45953, __active_45931_alt_45947, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_45931_use_dense_45950)
                    __active_45931_stored_45953 = glam_release!(__active_45931_stored_45953, glam_args)
                    if __active_45931_use_dense_45950[]
                        _active_45931 = glam_release!(_active_45931, glam_args)
                        _active_45931 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_45931_alt_45947, 0), ))
                        (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_use_dense_45950, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_9f86c5dbe8c34f51b3343295c1689ec9(__active_45931_alt_45947, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_use_dense_45950, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_45931, finch_size(__active_45931_alt_45947, 0))
                    end
                end
                __active_45931_in_dense_45949 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_45931_use_dense_45950, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_0b315742d59f4ccfa325ef18dd4e3613(__active_45931_use_dense_45950, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_45931_in_dense_45949)
                if __active_45931_use_dense_45950[]
                    __active_45931_use_dense_45950 = glam_release!(__active_45931_use_dense_45950, glam_args)
                    (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_8fc96b259f7949b3ba1ab705862aa363(_active_45931, weight, _weight_prev_45930, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_result_45936, _new_rank_last_45932, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_45931, 0))
                    if __active_result_45936_in_dense_45941[]
                        __active_result_45936_in_dense_45941 = glam_release!(__active_result_45936_in_dense_45941, glam_args)
                        _active_result_45936 = glam_release!(_active_result_45936, glam_args)
                        _active_result_45936 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_nonfill_45935, 1), ))
                        __active_result_45936_nnz_45944 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_45936_use_dense_45942 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_45936_to_sparse_45943 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_to_sparse_45943, __active_result_45936_use_dense_45942, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_7825029f5358467697aba2a403231be2(_active_45931, _G_nonfill_45935, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, _G_T_45955, _G_stored_45957, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_45936, __active_result_45936_nnz_45944, __active_result_45936_use_dense_45942, __active_result_45936_to_sparse_45943, finch_size(_active_45931, 0), finch_size(_G_nonfill_45935, 1), finch_size(_active_result_45936, 0))
                        __active_result_45936_nnz_45944 = glam_release!(__active_result_45936_nnz_45944, glam_args)
                        if __active_result_45936_to_sparse_45943[]
                            __active_result_45936_to_sparse_45943 = glam_release!(__active_result_45936_to_sparse_45943, glam_args)
                            __active_result_45936_alt_45939 = glam_release!(__active_result_45936_alt_45939, glam_args)
                            __active_result_45936_alt_45939 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_45936, 0), ))
                            (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_use_dense_45942, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_65ccaed81f804ec395325bf6428f676b(_active_result_45936, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_use_dense_45942, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_45936_alt_45939, finch_size(_active_result_45936, 0))
                        else
                            __active_result_45936_to_sparse_45943 = glam_release!(__active_result_45936_to_sparse_45943, glam_args)
                        end
                    else
                        __active_result_45936_in_dense_45941 = glam_release!(__active_result_45936_in_dense_45941, glam_args)
                        __active_result_45936_alt_45939 = glam_release!(__active_result_45936_alt_45939, glam_args)
                        __active_result_45936_alt_45939 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_nonfill_45935, 1), ))
                        (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_7a9de4e435734decb9e6225099eefbc2(_active_45931, _G_nonfill_45935, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, _G_T_45955, _G_stored_45957, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_45936_alt_45939, finch_size(_active_45931, 0), finch_size(_G_nonfill_45935, 1))
                        __active_result_45936_stored_45945 = glam_dimension_size(__active_result_45936_alt_45939, 0)
                        __active_result_45936_use_dense_45942 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_use_dense_45942, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ae5801b5643c4ec986cfc9cca8c2f679(__active_result_45936_stored_45945, __active_result_45936_alt_45939, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_45936_use_dense_45942)
                        __active_result_45936_stored_45945 = glam_release!(__active_result_45936_stored_45945, glam_args)
                        if __active_result_45936_use_dense_45942[]
                            _active_result_45936 = glam_release!(_active_result_45936, glam_args)
                            _active_result_45936 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_result_45936_alt_45939, 0), ))
                            (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_use_dense_45942, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_bb3c1280d0344a2e872093af274340eb(__active_result_45936_alt_45939, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_use_dense_45942, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_45936, finch_size(__active_result_45936_alt_45939, 0))
                        end
                    end
                else
                    __active_45931_use_dense_45950 = glam_release!(__active_45931_use_dense_45950, glam_args)
                    (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_3eb1a1059e1e414ea8def441a700e387(__active_45931_alt_45947, weight, _weight_prev_45930, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_45931_alt_45947, 0))
                    if __active_result_45936_in_dense_45941[]
                        __active_result_45936_in_dense_45941 = glam_release!(__active_result_45936_in_dense_45941, glam_args)
                        _active_result_45936 = glam_release!(_active_result_45936, glam_args)
                        _active_result_45936 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_nonfill_45935, 1), ))
                        __active_result_45936_nnz_45944 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_45936_use_dense_45942 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_45936_to_sparse_45943 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_to_sparse_45943, __active_result_45936_use_dense_45942, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_a51309ad053f4895b5a685330da02233(__active_45931_alt_45947, _G_nonfill_45935, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_in_dense_45949, __active_result_45936_alt_45939, _G_T_45955, _G_stored_45957, _active_45931, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_45936, __active_result_45936_nnz_45944, __active_result_45936_use_dense_45942, __active_result_45936_to_sparse_45943, finch_size(__active_45931_alt_45947, 0), finch_size(_G_nonfill_45935, 1), finch_size(_active_result_45936, 0))
                        __active_result_45936_nnz_45944 = glam_release!(__active_result_45936_nnz_45944, glam_args)
                        if __active_result_45936_to_sparse_45943[]
                            __active_result_45936_to_sparse_45943 = glam_release!(__active_result_45936_to_sparse_45943, glam_args)
                            __active_result_45936_alt_45939 = glam_release!(__active_result_45936_alt_45939, glam_args)
                            __active_result_45936_alt_45939 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_45936, 0), ))
                            (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_use_dense_45942, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_65ccaed81f804ec395325bf6428f676b(_active_result_45936, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_use_dense_45942, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_45936_alt_45939, finch_size(_active_result_45936, 0))
                        else
                            __active_result_45936_to_sparse_45943 = glam_release!(__active_result_45936_to_sparse_45943, glam_args)
                        end
                    else
                        __active_result_45936_in_dense_45941 = glam_release!(__active_result_45936_in_dense_45941, glam_args)
                        __active_result_45936_alt_45939 = glam_release!(__active_result_45936_alt_45939, glam_args)
                        __active_result_45936_alt_45939 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_nonfill_45935, 1), ))
                        (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_4c1d11b7ea70477195b706e5753c688f(__active_45931_alt_45947, _G_nonfill_45935, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_in_dense_45949, _G_T_45955, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_45936_alt_45939, finch_size(__active_45931_alt_45947, 0), finch_size(_G_nonfill_45935, 1))
                        __active_result_45936_stored_45945 = glam_dimension_size(__active_result_45936_alt_45939, 0)
                        __active_result_45936_use_dense_45942 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_use_dense_45942, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ae5801b5643c4ec986cfc9cca8c2f679(__active_result_45936_stored_45945, __active_result_45936_alt_45939, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_45936_use_dense_45942)
                        __active_result_45936_stored_45945 = glam_release!(__active_result_45936_stored_45945, glam_args)
                        if __active_result_45936_use_dense_45942[]
                            _active_result_45936 = glam_release!(_active_result_45936, glam_args)
                            _active_result_45936 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_result_45936_alt_45939, 0), ))
                            (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_use_dense_45942, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_bb3c1280d0344a2e872093af274340eb(__active_result_45936_alt_45939, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_use_dense_45942, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_45936, finch_size(__active_result_45936_alt_45939, 0))
                        end
                    end
                end
                __active_result_45936_in_dense_45941 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, __active_result_45936_use_dense_45942, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_92b15bfb0b544b53bfa8de2161c03437(__active_result_45936_use_dense_45942, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_45936_in_dense_45941)
                if __active_result_45936_use_dense_45942[]
                    __active_result_45936_use_dense_45942 = glam_release!(__active_result_45936_use_dense_45942, glam_args)
                    _push_pull_cost_45958 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_cost_45959 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_condition_45960 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _push_pull_condition_45960, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5cba1eccccc247469d13bd6ef635ef66(_active_result_45936, _G_T_45955, __G_T_45955_stored_45956, weight, G, _G_stored_45957, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_nonfill_45935, _active_45931, _new_rank_last_45932, _weight_prev_45930, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_45958, _push_pull_cost_45959, _push_pull_condition_45960)
                    _push_pull_cost_45958 = glam_release!(_push_pull_cost_45958, glam_args)
                    _push_pull_cost_45959 = glam_release!(_push_pull_cost_45959, glam_args)
                    if _push_pull_condition_45960[]
                        _push_pull_condition_45960 = glam_release!(_push_pull_condition_45960, glam_args)
                        _new_rank_new_45933 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_45936, 0), ))
                        _short_circuit_47631 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _new_rank_new_45933, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_5c05aacb602d4bc1b8b48034eb409fa6(_active_result_45936, _G_T_45955, weight, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_nonfill_45935, _G_stored_45957, _active_45931, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_45933, _short_circuit_47631, finch_size(_active_result_45936, 0), finch_size(_G_T_45955, 1))
                        _short_circuit_47631 = glam_release!(_short_circuit_47631, glam_args)
                        weight = glam_release!(weight, glam_args)
                    else
                        _push_pull_condition_45960 = glam_release!(_push_pull_condition_45960, glam_args)
                        _new_rank_new_45933 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_45936, 0), ))
                        (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _new_rank_new_45933, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_cb834542e8974bf19390184ff1f083c0(_active_result_45936, G, weight, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _new_rank_last_45932, _weight_prev_45930, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_45933, finch_size(_active_result_45936, 0), finch_size(G, 0))
                        weight = glam_release!(weight, glam_args)
                    end
                    _new_rank_merged_45934 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_45936, 0), ))
                    (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_merged_45934, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_a7dd6d08aa664782bf1ef5fbc3bf8049(_active_result_45936, _new_rank_new_45933, _new_rank_last_45932, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_45934, finch_size(_active_result_45936, 0))
                    _new_rank_last_45932 = glam_release!(_new_rank_last_45932, glam_args)
                    _new_rank_new_45933 = glam_release!(_new_rank_new_45933, glam_args)
                else
                    __active_result_45936_use_dense_45942 = glam_release!(__active_result_45936_use_dense_45942, glam_args)
                    ___active_result_45936_alt_45939_stored_45962 = glam_dimension_size(__active_result_45936_alt_45939, 0)
                    _push_pull_cost_45965 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_cost_45966 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_condition_45967 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _push_pull_condition_45967, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_aad6e0f069d14f2190b0a3729ef0799e(___active_result_45936_alt_45939_stored_45962, _G_T_45955, __G_T_45961_stored_45963, weight, G, _G_stored_45957, __G_T_45955_stored_45956, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_nonfill_45935, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_45965, _push_pull_cost_45966, _push_pull_condition_45967)
                    ___active_result_45936_alt_45939_stored_45962 = glam_release!(___active_result_45936_alt_45939_stored_45962, glam_args)
                    _push_pull_cost_45965 = glam_release!(_push_pull_cost_45965, glam_args)
                    _push_pull_cost_45966 = glam_release!(_push_pull_cost_45966, glam_args)
                    if _push_pull_condition_45967[]
                        _push_pull_condition_45967 = glam_release!(_push_pull_condition_45967, glam_args)
                        _new_rank_new_45933 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_45936_alt_45939, 0), ))
                        _short_circuit_47884 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _new_rank_new_45933, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_83b38c3e0c774ff285f7cb52ca3c7a34(__active_result_45936_alt_45939, _G_T_45955, weight, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_in_dense_45941, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_45933, _short_circuit_47884, finch_size(__active_result_45936_alt_45939, 0), finch_size(_G_T_45955, 1))
                        _short_circuit_47884 = glam_release!(_short_circuit_47884, glam_args)
                        weight = glam_release!(weight, glam_args)
                    else
                        _push_pull_condition_45967 = glam_release!(_push_pull_condition_45967, glam_args)
                        _new_rank_new_45933 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_45936_alt_45939, 0), ))
                        (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _new_rank_new_45933, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_ae073f0de9ff4e0e97fd6cbb1b40b964(__active_result_45936_alt_45939, G, weight, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_last_45932, _weight_prev_45930, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_45933, finch_size(__active_result_45936_alt_45939, 0), finch_size(G, 0))
                        weight = glam_release!(weight, glam_args)
                    end
                    _new_rank_merged_45934 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_45936_alt_45939, 0), ))
                    (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _new_rank_merged_45934, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_65462a4e1a64430485f77b7c832d04ad(__active_result_45936_alt_45939, _new_rank_new_45933, _new_rank_last_45932, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_45934, finch_size(__active_result_45936_alt_45939, 0))
                    _new_rank_last_45932 = glam_release!(_new_rank_last_45932, glam_args)
                    _new_rank_new_45933 = glam_release!(_new_rank_new_45933, glam_args)
                end
                _new_rank_last_45932 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_45934, 0), ))
                _new_rank_45921 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_45934, 0), ))
                rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _condition_45929 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _condition_45929, _new_rank_45921, _new_rank_last_45932, _weight_prev_45930, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_dbc77b58729f49158cdc143caa45b6be(_new_rank_merged_45934, teleport, rank, iter, max_iter, tolerance, __G_T_45955_stored_45956, __G_T_45961_stored_45963, __active_45931_alt_45947, __active_45931_in_dense_45949, __active_result_45936_alt_45939, __active_result_45936_in_dense_45941, _G_T_45955, _G_nonfill_45935, _G_stored_45957, _active_45931, _active_result_45936, _weight_prev_45930, G, degree, _new_rank_last_45932, _new_rank_45921, rank_diff, _condition_45929, finch_size(_new_rank_merged_45934, 0), finch_size(rank, 0), finch_size(_new_rank_45921, 0))
                _new_rank_merged_45934 = glam_release!(_new_rank_merged_45934, glam_args)
                rank_diff = glam_release!(rank_diff, glam_args)
            end
            _condition_45929 = glam_release!(_condition_45929, glam_args)
            break
        end
        _condition_45929 = glam_release!(_condition_45929, glam_args)
        __active_result_45936_in_alt_45946 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_45931_in_dense_45949, __active_result_45936_in_alt_45946, rank, ) = kernel_1cb144cee7f248cea21b831649e3dbc6(__active_result_45936_in_dense_45941, __active_45931_in_dense_45949, rank, __active_result_45936_in_alt_45946)
        __active_45931_alt_45947 = glam_release!(__active_45931_alt_45947, glam_args)
        __active_result_45936_alt_45939 = glam_release!(__active_result_45936_alt_45939, glam_args)
        __active_result_45936_in_dense_45941 = glam_release!(__active_result_45936_in_dense_45941, glam_args)
        _G_nonfill_45935 = glam_release!(_G_nonfill_45935, glam_args)
        _active_45931 = glam_release!(_active_45931, glam_args)
        _active_result_45936 = glam_release!(_active_result_45936, glam_args)
        _degree_45919 = glam_release!(_degree_45919, glam_args)
        _new_rank_45921 = glam_release!(_new_rank_45921, glam_args)
        _new_rank_last_45932 = glam_release!(_new_rank_last_45932, glam_args)
        _weight_prev_45930 = glam_release!(_weight_prev_45930, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_45936_in_alt_45946[]
            __active_result_45936_in_alt_45946 = glam_release!(__active_result_45936_in_alt_45946, glam_args)
        else
            __active_result_45936_in_alt_45946 = glam_release!(__active_result_45936_in_alt_45946, glam_args)
        end
        __active_45931_in_alt_45954 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_45931_in_alt_45954, rank, ) = kernel_b7bacde6c1cd4fb393f4f08ad5fa2ba6(__active_45931_in_dense_45949, rank, __active_45931_in_alt_45954)
        __active_45931_in_dense_45949 = glam_release!(__active_45931_in_dense_45949, glam_args)
        if __active_45931_in_alt_45954[]
            __active_45931_in_alt_45954 = glam_release!(__active_45931_in_alt_45954, glam_args)
        else
            __active_45931_in_alt_45954 = glam_release!(__active_45931_in_alt_45954, glam_args)
        end
        break
    end
    _condition_45929 = glam_release!(_condition_45929, glam_args)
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
