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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#39546 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#39546, G, damping, max_iter, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_76201eca728d49a4882a621fccaba4f6(v0,v1,v2,v3,v4)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#39542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#39543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#39552 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#39552, #degree#39542, #rank#39543, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_333ef204cdf44c02b3b4ace1d5ee46f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: #rank#39543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#39542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#39561 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #degree#39542, #init_arg#39561, #rank#39543, #weight_prev#39553, G, degree, iter, max_iter, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_1701cc7f468444fa96742fbb1f556b0c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#39543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#39542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#39544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#39552 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#39560 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#39554, #condition#39552, #degree#39542, #init_arg#39560, #new_rank#39544, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_c1769670bff24351841cc9881470872b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v25,v26)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#39552 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#39542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#39544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#39563 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_nonfill#39558, #active#39554, #condition#39552, #degree#39542, #init_arg#39563, #new_rank#39544, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_e9e57551627f4188b5f2cb9cf2265dec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#39552 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#39542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#39544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#39571 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_nonfill#39558, #condition#39552, #degree#39542, #init_arg#39571, #new_rank#39544, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_6d97b6961ed9442f9327d56d503da023(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= true
        v16 .= 0
        v16[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v15,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 6
# arguments: ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#39552 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#39542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#39544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_nonfill#39558, #condition#39552, #degree#39542, #new_rank#39544, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_51aa4c4e84fd4e66bf7f1f2e63091354(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v16,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 7
# arguments: #new_rank#39544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#39542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#39556 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#39557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#39552 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_nonfill#39558, #active#39554, #active_result#39559, #condition#39552, #new_rank#39544, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_9977b83207e14985ad25bcca332bfd14(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v27,v28,v31,v36,v37,v39)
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
# arguments: #new_rank#39544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_8ba6ccabbaa94c1da9e5f95ca1122220(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0.0
        for v38 = 1:v22
            v21[v38] <<Finch.initwrite(0.0)>>= (v0[v38] / v1[v38])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v1,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 9
# arguments: #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#39554_nnz#39575 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#39554_use_dense#39573 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#39554_to_sparse#39574 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_to_sparse#39574, ##active#39554_use_dense#39573, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_812913e08f564a05836a6b567e58b7e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v37)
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
# arguments: #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_use_dense#39573 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_use_dense#39573, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_d90c4f67bc8b4e0ebb89dc92120ed1a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_5a067e4dfa884b988900aa0438ca8542(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##active#39554_stored#39576 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#39554_use_dense#39573 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_use_dense#39573, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_354e7eeadf5d4e5ba8a21fb2d29adbb9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v1,v21,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 13
# arguments: ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_use_dense#39573 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_use_dense#39573, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_78df2cf901fa4d19ae8172795e098816(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v36 = 1:v21
            v20[v36] <<Finch.initwrite(false)>>= v0[v36]
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 14
# arguments: ##active#39554_use_dense#39573 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active#39554_use_dense#39573, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_f9a1fe5142c04dff9fc5f973b4f028fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v21,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 15
# arguments: #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_3b37bbcd6786476faf5a3e6cf80138f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v36 = 1:v21
            if v0[v36]
                v2[v36] := v1[v36]
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v2,v14,v15,v16,v17,v18,v19,v20,v1
    end
end)

# block kernel 16
# arguments: #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_nnz#39567 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#39559_use_dense#39565 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_to_sparse#39566 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_to_sparse#39566, ##active_result#39559_use_dense#39565, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_a3207c2131e64f449ee3cdb7bfe453c0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v37)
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
# arguments: #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_use_dense#39565 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_use_dense#39565, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_1f09f9c2ff2c4fc59be094086207809e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_42dfa7555d0b4a95b5726b6b242054f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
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
# arguments: ##active_result#39559_stored#39568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#39559_use_dense#39565 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_use_dense#39565, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_50e9b027141b41a98e379e58541b8414(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v4,v5,v1,v21,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 20
# arguments: ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_use_dense#39565 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_use_dense#39565, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_e3a944259ea74fb685b348322ffc8971(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v36 = 1:v21
            v20[v36] <<Finch.initwrite(false)>>= v0[v36]
        end
        return v1,v2,v3,v4,v0,v5,v6,v7,v8,v9,v20,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 21
# arguments: ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_83cab939b61a4e02a6cbe3d5fd7bcc57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v36 = 1:v21
            if v0[v36]
                v2[v36] := v1[v36]
            end
        end
        return v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v2,v14,v15,v16,v17,v18,v19,v20,v1
    end
end)

# block kernel 22
# arguments: ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_nnz#39567 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#39559_use_dense#39565 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_to_sparse#39566 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_to_sparse#39566, ##active_result#39559_use_dense#39565, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_5d7df010762a48eebc8d6a0366cf525c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v37)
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
# arguments: #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_use_dense#39565 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_use_dense#39565, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_1f09f9c2ff2c4fc59be094086207809e

# block kernel 24
# arguments: ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_ec13c2fb76e643fe8ed2a901e308cb06(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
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
# arguments: ##active_result#39559_stored#39568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#39559_use_dense#39565 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_use_dense#39565, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_50e9b027141b41a98e379e58541b8414

# block kernel 26
# arguments: ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_use_dense#39565 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_use_dense#39565, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_e3a944259ea74fb685b348322ffc8971

# block kernel 27
# arguments: ##active_result#39559_use_dense#39565 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, ##active_result#39559_use_dense#39565, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_54fc9860dd234c42bb507c2c2dc8a171(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v21,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 28
# arguments: #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#39581 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#39582 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#39583 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #push_pull_condition#39583, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_e48647f0e05e428987e1a0403b6e073c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#39556 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#41254 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #new_rank_new#39556, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_16a2cab859544c7684cca342ccacad79(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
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
# arguments: #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#39556 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #new_rank_new#39556, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_99f40d71d1da40d6b4b9f4b10ad269bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#39556 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#39557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_merged#39557, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_c2146cdb9b7645daaf782fe7a056de17(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0.0
        for v38 = 1:v22
            v21[v38] <<Finch.initwrite(0.0)>>= ifelse(v0[v38],v1[v38],v2[v38])
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v0,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 32
# arguments: ###active_result#39559_alt#39562_stored#39585 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#39588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#39589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#39590 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #push_pull_condition#39590, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_c974a20e4f5f455cb2ea079ea70e4492(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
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
# arguments: ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#39556 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#41507 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #new_rank_new#39556, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_c704ee4bd53040aeb848a1f77db8428f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25)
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
# arguments: ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#39556 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_last#39555, #new_rank_new#39556, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_5a2e441a73224f78b624b79d02e545a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_new#39556 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_merged#39557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #new_rank_merged#39557, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_12f4bc527bda4953a33ddc54ff1c8c5e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0.0
        for v38 = 1:v22
            v21[v38] <<Finch.initwrite(0.0)>>= ifelse(v0[v38],v1[v38],v2[v38])
        end
        return v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v21,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 36
# arguments: #new_rank_merged#39557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39578_stored#39579 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#39584_stored#39586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#39554_alt#39570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#39559_alt#39562 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#39578 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#39558 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#39580 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#39554 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#39559 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#39553 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#39555 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#39544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#39552 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#39578_stored#39579, ##G_T#39584_stored#39586, ##active#39554_alt#39570, ##active#39554_in_dense#39572, ##active_result#39559_alt#39562, ##active_result#39559_in_dense#39564, #G_T#39578, #G_nonfill#39558, #G_stored#39580, #active#39554, #active_result#39559, #condition#39552, #new_rank#39544, #new_rank_last#39555, #weight_prev#39553, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_7574cfd0202442bd9954b4ed36c81a75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v39)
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
# arguments: ##active_result#39559_in_dense#39564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#39559_in_alt#39569 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#39554_in_dense#39572, ##active_result#39559_in_alt#39569, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8939c47644b04e978dfd9cc99cb3c5a6(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 38
# arguments: ##active#39554_in_dense#39572 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#39554_in_alt#39577 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#39554_in_alt#39577, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4d11c609bd184262bf499b63538e0adb(v0,v1,v2)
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
    local _init_arg_39546, rank, degree, _degree_39542, teleport, _rank_39543, rank_diff, iter, _condition_39552, weight, _weight_prev_39553, _init_arg_39561, _active_39554, new_rank, _new_rank_39544, _init_arg_39560, _new_rank_last_39555, _active_result_39559, _G_nonfill_39558, _init_arg_39563, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _init_arg_39571, __active_39554_alt_39570, __active_39554_in_dense_39572, _new_rank_new_39556, _new_rank_merged_39557, _G_T_39578, _G_stored_39580, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_nnz_39575, __active_39554_use_dense_39573, __active_39554_to_sparse_39574, __active_39554_stored_39576, __active_result_39559_nnz_39567, __active_result_39559_use_dense_39565, __active_result_39559_to_sparse_39566, __active_result_39559_stored_39568, _push_pull_cost_39581, _push_pull_cost_39582, _push_pull_condition_39583, _short_circuit_41254, ___active_result_39559_alt_39562_stored_39585, _push_pull_cost_39588, _push_pull_cost_39589, _push_pull_condition_39590, _short_circuit_41507, __active_result_39559_in_alt_39569, __active_39554_in_alt_39577
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_39546 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_39546, G, damping, max_iter, tolerance, ) = kernel_76201eca728d49a4882a621fccaba4f6(G, damping, max_iter, tolerance, _init_arg_39546)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_39546[]))), Int(_init_arg_39546[])))
    _init_arg_39546 = glam_release!(_init_arg_39546, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    _degree_39542 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_39543 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_39552 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_39552, _degree_39542, _rank_39543, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_333ef204cdf44c02b3b4ace1d5ee46f0(G, damping, rank, max_iter, tolerance, degree, _degree_39542, teleport, _rank_39543, rank_diff, iter, _condition_39552, finch_size(G, 0), finch_size(G, 1), finch_size(rank, 0), finch_size(degree, 0), finch_size(_degree_39542, 0), finch_size(_rank_39543, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_39552[]
        _condition_39552 = glam_release!(_condition_39552, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_39543, 0), ))
        _weight_prev_39553 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_39543, 0), ))
        _init_arg_39561 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_degree_39542, _init_arg_39561, _rank_39543, _weight_prev_39553, G, degree, iter, max_iter, teleport, tolerance, weight, ) = kernel_1701cc7f468444fa96742fbb1f556b0c(_rank_39543, _degree_39542, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_39553, _init_arg_39561, finch_size(_rank_39543, 0), finch_size(weight, 0))
        rank = glam_release!(rank, glam_args)
        _active_39554 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_39561[]))), Int(_init_arg_39561[])))
        _init_arg_39561 = glam_release!(_init_arg_39561, glam_args)
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_39544 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_39552 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_39560 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_39554, _condition_39552, _degree_39542, _init_arg_39560, _new_rank_39544, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_c1769670bff24351841cc9881470872b(G, weight, teleport, _rank_39543, iter, max_iter, tolerance, _active_39554, _degree_39542, _weight_prev_39553, degree, new_rank, _new_rank_39544, rank_diff, rank, _condition_39552, _init_arg_39560, finch_size(G, 0), finch_size(G, 1), finch_size(_rank_39543, 0), finch_size(new_rank, 0), finch_size(_new_rank_39544, 0))
        _rank_39543 = glam_release!(_rank_39543, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_39559 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_39560[]))), Int(_init_arg_39560[])))
        _init_arg_39560 = glam_release!(_init_arg_39560, glam_args)
        _G_nonfill_39558 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), finch_size(G, 1), ))
        _init_arg_39563 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_G_nonfill_39558, _active_39554, _condition_39552, _degree_39542, _init_arg_39563, _new_rank_39544, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_e9e57551627f4188b5f2cb9cf2265dec(G, _active_result_39559, _active_39554, _condition_39552, _degree_39542, _new_rank_39544, _new_rank_last_39555, _weight_prev_39553, degree, iter, max_iter, rank, teleport, tolerance, _G_nonfill_39558, _init_arg_39563, finch_size(G, 0), finch_size(G, 1))
        _active_result_39559 = glam_release!(_active_result_39559, glam_args)
        __active_result_39559_alt_39562 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_39563[]))), Int(_init_arg_39563[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_39563[])), Finch.PlusOneVector(Int64[])))
        _init_arg_39563 = glam_release!(_init_arg_39563, glam_args)
        __active_result_39559_in_dense_39564 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_39571 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_nonfill_39558, _condition_39552, _degree_39542, _init_arg_39571, _new_rank_39544, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_6d97b6961ed9442f9327d56d503da023(_active_39554, __active_result_39559_alt_39562, _G_nonfill_39558, _condition_39552, _degree_39542, _new_rank_39544, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_39559_in_dense_39564, _init_arg_39571)
        _active_39554 = glam_release!(_active_39554, glam_args)
        __active_39554_alt_39570 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_39571[]))), Int(_init_arg_39571[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_39571[])), Finch.PlusOneVector(Int64[])))
        _init_arg_39571 = glam_release!(_init_arg_39571, glam_args)
        __active_39554_in_dense_39572 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_nonfill_39558, _condition_39552, _degree_39542, _new_rank_39544, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_51aa4c4e84fd4e66bf7f1f2e63091354(__active_39554_alt_39570, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_nonfill_39558, _condition_39552, _degree_39542, _new_rank_39544, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, __active_39554_in_dense_39572)
        while _condition_39552[]
            _condition_39552 = glam_release!(_condition_39552, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_39544, 0), ))
            _active_39554 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_39544, 0), ))
            _active_result_39559 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_39544, 0), ))
            _new_rank_new_39556 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_39544, 0), ))
            _new_rank_merged_39557 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_39544, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_39552 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(_new_rank_last_39555, glam_args)
            (__active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_nonfill_39558, _active_39554, _active_result_39559, _condition_39552, _new_rank_39544, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_9977b83207e14985ad25bcca332bfd14(_new_rank_39544, _degree_39542, _weight_prev_39553, _G_nonfill_39558, G, _new_rank_last_39555, teleport, rank, iter, max_iter, tolerance, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, degree, weight, _active_39554, _active_result_39559, _new_rank_new_39556, _new_rank_merged_39557, rank_diff, _condition_39552, finch_size(_new_rank_39544, 0), finch_size(_weight_prev_39553, 0), finch_size(_G_nonfill_39558, 1), finch_size(G, 0), finch_size(rank, 0), finch_size(_active_39554, 0), finch_size(_active_result_39559, 0), finch_size(_new_rank_merged_39557, 0))
            _degree_39542 = glam_release!(_degree_39542, glam_args)
            _new_rank_new_39556 = glam_release!(_new_rank_new_39556, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
            weight = glam_release!(weight, glam_args)
            _G_T_39578 = glam_transpose(G, (1, 0,))
            _G_stored_39580 = glam_dimension_size(G, 1)
            __G_T_39578_stored_39579 = glam_dimension_size(_G_T_39578, 1)
            __G_T_39584_stored_39586 = glam_dimension_size(_G_T_39578, 1)
            while _condition_39552[]
                _condition_39552 = glam_release!(_condition_39552, glam_args)
                weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_39544, 0), ))
                (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_8ba6ccabbaa94c1da9e5f95ca1122220(_new_rank_39544, degree, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, iter, max_iter, rank, teleport, tolerance, weight, finch_size(_new_rank_39544, 0))
                _new_rank_39544 = glam_release!(_new_rank_39544, glam_args)
                if __active_39554_in_dense_39572[]
                    __active_39554_in_dense_39572 = glam_release!(__active_39554_in_dense_39572, glam_args)
                    _active_39554 = glam_release!(_active_39554, glam_args)
                    _active_39554 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_39553, 0), ))
                    __active_39554_nnz_39575 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_39554_use_dense_39573 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_39554_to_sparse_39574 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_to_sparse_39574, __active_39554_use_dense_39573, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_812913e08f564a05836a6b567e58b7e0(_weight_prev_39553, weight, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_result_39559, _new_rank_last_39555, G, degree, iter, max_iter, rank, teleport, tolerance, _active_39554, __active_39554_nnz_39575, __active_39554_use_dense_39573, __active_39554_to_sparse_39574, finch_size(_weight_prev_39553, 0), finch_size(_active_39554, 0))
                    __active_39554_nnz_39575 = glam_release!(__active_39554_nnz_39575, glam_args)
                    if __active_39554_to_sparse_39574[]
                        __active_39554_to_sparse_39574 = glam_release!(__active_39554_to_sparse_39574, glam_args)
                        __active_39554_alt_39570 = glam_release!(__active_39554_alt_39570, glam_args)
                        __active_39554_alt_39570 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_39554, 0), ))
                        (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_use_dense_39573, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d90c4f67bc8b4e0ebb89dc92120ed1a6(_active_39554, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_use_dense_39573, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_39554_alt_39570, finch_size(_active_39554, 0))
                    else
                        __active_39554_to_sparse_39574 = glam_release!(__active_39554_to_sparse_39574, glam_args)
                    end
                else
                    __active_39554_in_dense_39572 = glam_release!(__active_39554_in_dense_39572, glam_args)
                    __active_39554_alt_39570 = glam_release!(__active_39554_alt_39570, glam_args)
                    __active_39554_alt_39570 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_weight_prev_39553, 0), ))
                    (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5a067e4dfa884b988900aa0438ca8542(_weight_prev_39553, weight, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, G, degree, iter, max_iter, rank, teleport, tolerance, __active_39554_alt_39570, finch_size(_weight_prev_39553, 0))
                    __active_39554_stored_39576 = glam_dimension_size(__active_39554_alt_39570, 0)
                    __active_39554_use_dense_39573 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_use_dense_39573, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_354e7eeadf5d4e5ba8a21fb2d29adbb9(__active_39554_stored_39576, __active_39554_alt_39570, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_39554_use_dense_39573)
                    __active_39554_stored_39576 = glam_release!(__active_39554_stored_39576, glam_args)
                    if __active_39554_use_dense_39573[]
                        _active_39554 = glam_release!(_active_39554, glam_args)
                        _active_39554 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_39554_alt_39570, 0), ))
                        (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_use_dense_39573, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_78df2cf901fa4d19ae8172795e098816(__active_39554_alt_39570, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_use_dense_39573, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_39554, finch_size(__active_39554_alt_39570, 0))
                    end
                end
                __active_39554_in_dense_39572 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_39554_use_dense_39573, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_f9a1fe5142c04dff9fc5f973b4f028fc(__active_39554_use_dense_39573, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_39554_in_dense_39572)
                if __active_39554_use_dense_39573[]
                    __active_39554_use_dense_39573 = glam_release!(__active_39554_use_dense_39573, glam_args)
                    (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_3b37bbcd6786476faf5a3e6cf80138f0(_active_39554, weight, _weight_prev_39553, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_result_39559, _new_rank_last_39555, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_39554, 0))
                    if __active_result_39559_in_dense_39564[]
                        __active_result_39559_in_dense_39564 = glam_release!(__active_result_39559_in_dense_39564, glam_args)
                        _active_result_39559 = glam_release!(_active_result_39559, glam_args)
                        _active_result_39559 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_nonfill_39558, 1), ))
                        __active_result_39559_nnz_39567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_39559_use_dense_39565 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_39559_to_sparse_39566 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_to_sparse_39566, __active_result_39559_use_dense_39565, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_a3207c2131e64f449ee3cdb7bfe453c0(_active_39554, _G_nonfill_39558, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, _G_T_39578, _G_stored_39580, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_39559, __active_result_39559_nnz_39567, __active_result_39559_use_dense_39565, __active_result_39559_to_sparse_39566, finch_size(_active_39554, 0), finch_size(_G_nonfill_39558, 1), finch_size(_active_result_39559, 0))
                        __active_result_39559_nnz_39567 = glam_release!(__active_result_39559_nnz_39567, glam_args)
                        if __active_result_39559_to_sparse_39566[]
                            __active_result_39559_to_sparse_39566 = glam_release!(__active_result_39559_to_sparse_39566, glam_args)
                            __active_result_39559_alt_39562 = glam_release!(__active_result_39559_alt_39562, glam_args)
                            __active_result_39559_alt_39562 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_39559, 0), ))
                            (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_use_dense_39565, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_1f09f9c2ff2c4fc59be094086207809e(_active_result_39559, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_use_dense_39565, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_39559_alt_39562, finch_size(_active_result_39559, 0))
                        else
                            __active_result_39559_to_sparse_39566 = glam_release!(__active_result_39559_to_sparse_39566, glam_args)
                        end
                    else
                        __active_result_39559_in_dense_39564 = glam_release!(__active_result_39559_in_dense_39564, glam_args)
                        __active_result_39559_alt_39562 = glam_release!(__active_result_39559_alt_39562, glam_args)
                        __active_result_39559_alt_39562 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_nonfill_39558, 1), ))
                        (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_42dfa7555d0b4a95b5726b6b242054f4(_active_39554, _G_nonfill_39558, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, _G_T_39578, _G_stored_39580, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_39559_alt_39562, finch_size(_active_39554, 0), finch_size(_G_nonfill_39558, 1))
                        __active_result_39559_stored_39568 = glam_dimension_size(__active_result_39559_alt_39562, 0)
                        __active_result_39559_use_dense_39565 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_use_dense_39565, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_50e9b027141b41a98e379e58541b8414(__active_result_39559_stored_39568, __active_result_39559_alt_39562, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_39559_use_dense_39565)
                        __active_result_39559_stored_39568 = glam_release!(__active_result_39559_stored_39568, glam_args)
                        if __active_result_39559_use_dense_39565[]
                            _active_result_39559 = glam_release!(_active_result_39559, glam_args)
                            _active_result_39559 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_result_39559_alt_39562, 0), ))
                            (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_use_dense_39565, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e3a944259ea74fb685b348322ffc8971(__active_result_39559_alt_39562, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_use_dense_39565, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_39559, finch_size(__active_result_39559_alt_39562, 0))
                        end
                    end
                else
                    __active_39554_use_dense_39573 = glam_release!(__active_39554_use_dense_39573, glam_args)
                    (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_83cab939b61a4e02a6cbe3d5fd7bcc57(__active_39554_alt_39570, weight, _weight_prev_39553, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_39554_alt_39570, 0))
                    if __active_result_39559_in_dense_39564[]
                        __active_result_39559_in_dense_39564 = glam_release!(__active_result_39559_in_dense_39564, glam_args)
                        _active_result_39559 = glam_release!(_active_result_39559, glam_args)
                        _active_result_39559 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_nonfill_39558, 1), ))
                        __active_result_39559_nnz_39567 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_39559_use_dense_39565 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_39559_to_sparse_39566 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_to_sparse_39566, __active_result_39559_use_dense_39565, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5d7df010762a48eebc8d6a0366cf525c(__active_39554_alt_39570, _G_nonfill_39558, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_in_dense_39572, __active_result_39559_alt_39562, _G_T_39578, _G_stored_39580, _active_39554, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_39559, __active_result_39559_nnz_39567, __active_result_39559_use_dense_39565, __active_result_39559_to_sparse_39566, finch_size(__active_39554_alt_39570, 0), finch_size(_G_nonfill_39558, 1), finch_size(_active_result_39559, 0))
                        __active_result_39559_nnz_39567 = glam_release!(__active_result_39559_nnz_39567, glam_args)
                        if __active_result_39559_to_sparse_39566[]
                            __active_result_39559_to_sparse_39566 = glam_release!(__active_result_39559_to_sparse_39566, glam_args)
                            __active_result_39559_alt_39562 = glam_release!(__active_result_39559_alt_39562, glam_args)
                            __active_result_39559_alt_39562 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_39559, 0), ))
                            (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_use_dense_39565, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_1f09f9c2ff2c4fc59be094086207809e(_active_result_39559, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_use_dense_39565, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_39559_alt_39562, finch_size(_active_result_39559, 0))
                        else
                            __active_result_39559_to_sparse_39566 = glam_release!(__active_result_39559_to_sparse_39566, glam_args)
                        end
                    else
                        __active_result_39559_in_dense_39564 = glam_release!(__active_result_39559_in_dense_39564, glam_args)
                        __active_result_39559_alt_39562 = glam_release!(__active_result_39559_alt_39562, glam_args)
                        __active_result_39559_alt_39562 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_nonfill_39558, 1), ))
                        (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_ec13c2fb76e643fe8ed2a901e308cb06(__active_39554_alt_39570, _G_nonfill_39558, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_in_dense_39572, _G_T_39578, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_39559_alt_39562, finch_size(__active_39554_alt_39570, 0), finch_size(_G_nonfill_39558, 1))
                        __active_result_39559_stored_39568 = glam_dimension_size(__active_result_39559_alt_39562, 0)
                        __active_result_39559_use_dense_39565 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_use_dense_39565, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_50e9b027141b41a98e379e58541b8414(__active_result_39559_stored_39568, __active_result_39559_alt_39562, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_39559_use_dense_39565)
                        __active_result_39559_stored_39568 = glam_release!(__active_result_39559_stored_39568, glam_args)
                        if __active_result_39559_use_dense_39565[]
                            _active_result_39559 = glam_release!(_active_result_39559, glam_args)
                            _active_result_39559 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_result_39559_alt_39562, 0), ))
                            (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_use_dense_39565, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e3a944259ea74fb685b348322ffc8971(__active_result_39559_alt_39562, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_use_dense_39565, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_39559, finch_size(__active_result_39559_alt_39562, 0))
                        end
                    end
                end
                __active_result_39559_in_dense_39564 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, __active_result_39559_use_dense_39565, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_54fc9860dd234c42bb507c2c2dc8a171(__active_result_39559_use_dense_39565, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_39559_in_dense_39564)
                if __active_result_39559_use_dense_39565[]
                    __active_result_39559_use_dense_39565 = glam_release!(__active_result_39559_use_dense_39565, glam_args)
                    _push_pull_cost_39581 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_cost_39582 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_condition_39583 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _push_pull_condition_39583, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e48647f0e05e428987e1a0403b6e073c(_active_result_39559, _G_T_39578, __G_T_39578_stored_39579, weight, G, _G_stored_39580, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_nonfill_39558, _active_39554, _new_rank_last_39555, _weight_prev_39553, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_39581, _push_pull_cost_39582, _push_pull_condition_39583)
                    _push_pull_cost_39581 = glam_release!(_push_pull_cost_39581, glam_args)
                    _push_pull_cost_39582 = glam_release!(_push_pull_cost_39582, glam_args)
                    if _push_pull_condition_39583[]
                        _push_pull_condition_39583 = glam_release!(_push_pull_condition_39583, glam_args)
                        _new_rank_new_39556 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_39559, 0), ))
                        _short_circuit_41254 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _new_rank_new_39556, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_16a2cab859544c7684cca342ccacad79(_active_result_39559, _G_T_39578, weight, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_nonfill_39558, _G_stored_39580, _active_39554, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_39556, _short_circuit_41254, finch_size(_active_result_39559, 0), finch_size(_G_T_39578, 1))
                        _short_circuit_41254 = glam_release!(_short_circuit_41254, glam_args)
                        weight = glam_release!(weight, glam_args)
                    else
                        _push_pull_condition_39583 = glam_release!(_push_pull_condition_39583, glam_args)
                        _new_rank_new_39556 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_39559, 0), ))
                        (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _new_rank_new_39556, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_99f40d71d1da40d6b4b9f4b10ad269bb(_active_result_39559, G, weight, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _new_rank_last_39555, _weight_prev_39553, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_39556, finch_size(_active_result_39559, 0), finch_size(G, 0))
                        weight = glam_release!(weight, glam_args)
                    end
                    _new_rank_merged_39557 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_39559, 0), ))
                    (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_merged_39557, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_c2146cdb9b7645daaf782fe7a056de17(_active_result_39559, _new_rank_new_39556, _new_rank_last_39555, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_39557, finch_size(_active_result_39559, 0))
                    _new_rank_last_39555 = glam_release!(_new_rank_last_39555, glam_args)
                    _new_rank_new_39556 = glam_release!(_new_rank_new_39556, glam_args)
                else
                    __active_result_39559_use_dense_39565 = glam_release!(__active_result_39559_use_dense_39565, glam_args)
                    ___active_result_39559_alt_39562_stored_39585 = glam_dimension_size(__active_result_39559_alt_39562, 0)
                    _push_pull_cost_39588 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_cost_39589 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _push_pull_condition_39590 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _push_pull_condition_39590, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_c974a20e4f5f455cb2ea079ea70e4492(___active_result_39559_alt_39562_stored_39585, _G_T_39578, __G_T_39584_stored_39586, weight, G, _G_stored_39580, __G_T_39578_stored_39579, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_nonfill_39558, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_39588, _push_pull_cost_39589, _push_pull_condition_39590)
                    ___active_result_39559_alt_39562_stored_39585 = glam_release!(___active_result_39559_alt_39562_stored_39585, glam_args)
                    _push_pull_cost_39588 = glam_release!(_push_pull_cost_39588, glam_args)
                    _push_pull_cost_39589 = glam_release!(_push_pull_cost_39589, glam_args)
                    if _push_pull_condition_39590[]
                        _push_pull_condition_39590 = glam_release!(_push_pull_condition_39590, glam_args)
                        _new_rank_new_39556 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_39559_alt_39562, 0), ))
                        _short_circuit_41507 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _new_rank_new_39556, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_c704ee4bd53040aeb848a1f77db8428f(__active_result_39559_alt_39562, _G_T_39578, weight, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_in_dense_39564, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_39556, _short_circuit_41507, finch_size(__active_result_39559_alt_39562, 0), finch_size(_G_T_39578, 1))
                        _short_circuit_41507 = glam_release!(_short_circuit_41507, glam_args)
                        weight = glam_release!(weight, glam_args)
                    else
                        _push_pull_condition_39590 = glam_release!(_push_pull_condition_39590, glam_args)
                        _new_rank_new_39556 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_39559_alt_39562, 0), ))
                        (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _new_rank_new_39556, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_5a2e441a73224f78b624b79d02e545a6(__active_result_39559_alt_39562, G, weight, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_last_39555, _weight_prev_39553, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_39556, finch_size(__active_result_39559_alt_39562, 0), finch_size(G, 0))
                        weight = glam_release!(weight, glam_args)
                    end
                    _new_rank_merged_39557 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_39559_alt_39562, 0), ))
                    (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _new_rank_merged_39557, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_12f4bc527bda4953a33ddc54ff1c8c5e(__active_result_39559_alt_39562, _new_rank_new_39556, _new_rank_last_39555, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_merged_39557, finch_size(__active_result_39559_alt_39562, 0))
                    _new_rank_last_39555 = glam_release!(_new_rank_last_39555, glam_args)
                    _new_rank_new_39556 = glam_release!(_new_rank_new_39556, glam_args)
                end
                _new_rank_last_39555 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_39557, 0), ))
                _new_rank_39544 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_39557, 0), ))
                rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _condition_39552 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _condition_39552, _new_rank_39544, _new_rank_last_39555, _weight_prev_39553, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_7574cfd0202442bd9954b4ed36c81a75(_new_rank_merged_39557, teleport, rank, iter, max_iter, tolerance, __G_T_39578_stored_39579, __G_T_39584_stored_39586, __active_39554_alt_39570, __active_39554_in_dense_39572, __active_result_39559_alt_39562, __active_result_39559_in_dense_39564, _G_T_39578, _G_nonfill_39558, _G_stored_39580, _active_39554, _active_result_39559, _weight_prev_39553, G, degree, _new_rank_last_39555, _new_rank_39544, rank_diff, _condition_39552, finch_size(_new_rank_merged_39557, 0), finch_size(rank, 0), finch_size(_new_rank_39544, 0))
                _new_rank_merged_39557 = glam_release!(_new_rank_merged_39557, glam_args)
                rank_diff = glam_release!(rank_diff, glam_args)
            end
            _condition_39552 = glam_release!(_condition_39552, glam_args)
            break
        end
        _condition_39552 = glam_release!(_condition_39552, glam_args)
        __active_result_39559_in_alt_39569 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_39554_in_dense_39572, __active_result_39559_in_alt_39569, rank, ) = kernel_8939c47644b04e978dfd9cc99cb3c5a6(__active_result_39559_in_dense_39564, __active_39554_in_dense_39572, rank, __active_result_39559_in_alt_39569)
        __active_39554_alt_39570 = glam_release!(__active_39554_alt_39570, glam_args)
        __active_result_39559_alt_39562 = glam_release!(__active_result_39559_alt_39562, glam_args)
        __active_result_39559_in_dense_39564 = glam_release!(__active_result_39559_in_dense_39564, glam_args)
        _G_nonfill_39558 = glam_release!(_G_nonfill_39558, glam_args)
        _active_39554 = glam_release!(_active_39554, glam_args)
        _active_result_39559 = glam_release!(_active_result_39559, glam_args)
        _degree_39542 = glam_release!(_degree_39542, glam_args)
        _new_rank_39544 = glam_release!(_new_rank_39544, glam_args)
        _new_rank_last_39555 = glam_release!(_new_rank_last_39555, glam_args)
        _weight_prev_39553 = glam_release!(_weight_prev_39553, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_39559_in_alt_39569[]
            __active_result_39559_in_alt_39569 = glam_release!(__active_result_39559_in_alt_39569, glam_args)
        else
            __active_result_39559_in_alt_39569 = glam_release!(__active_result_39559_in_alt_39569, glam_args)
        end
        __active_39554_in_alt_39577 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_39554_in_alt_39577, rank, ) = kernel_4d11c609bd184262bf499b63538e0adb(__active_39554_in_dense_39572, rank, __active_39554_in_alt_39577)
        __active_39554_in_dense_39572 = glam_release!(__active_39554_in_dense_39572, glam_args)
        if __active_39554_in_alt_39577[]
            __active_39554_in_alt_39577 = glam_release!(__active_39554_in_alt_39577, glam_args)
        else
            __active_39554_in_alt_39577 = glam_release!(__active_39554_in_alt_39577, glam_args)
        end
        break
    end
    _condition_39552 = glam_release!(_condition_39552, glam_args)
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
