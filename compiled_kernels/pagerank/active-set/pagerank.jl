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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#21997 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#21997, G, damping, max_iter, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_1f815bf5f46c4fab8653b4e7df09d6b9(v0,v1,v2,v3,v4)
        v4 .= 0
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#21993 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#21994 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22003 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#22003, #degree#21993, #rank#21994, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_5574ee5d2be2424193cde0252ebd7013(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: #rank#21994 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#21993 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#21995 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#22003 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#22009 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: #G_nonfill#22009, #condition#22003, #new_rank#21995, #new_rank_last#22006, #weight_prev#22004, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v17 = 1
        v18 = 1
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_974124bf12854abdb0cbab4d3ce9a0de(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17,v18,v21,v22)
        v8 .= 0.0
        for v26 = 1:v15
            v8[v26] <<Finch.initwrite(0.0)>>= (v0[v26] / v1[v26])
        end
        v9 .= 0.0
        for v27 = 1:v17
            if !isequal(v8[v27],0.0)
                for v28 = 1:v18
                    v9[v28] += (v2[v28,v27] * v8[v27])
                end
            end
        end
        v10 .= 0.0
        for v29 = 1:v21
            v10[v29] <<Finch.initwrite(0.0)>>= (v9[v29] + v3[])
        end
        v11 .= 0.0
        for v30 = 1:v15
            v11[] += abs((v0[v30] - v10[v30]))
        end
        v12 .= 0.0
        for v31 = 1:v22
            v12[v31] <<Finch.initwrite(0.0)>>= v10[v31]
        end
        v4[] += 1
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= Finch.and((v4[] < v5[]),(v11[] > v6[]))
        v14 .= false
        for v32 = 1:v17
            for v33 = 1:v18
                if !isequal(!isequal(v2[v33,v32],0),false)
                    v14[v33,v32] <<Finch.initwrite(false)>>= !isequal(v2[v33,v32],0)
                end
            end
        end
        return v14,v13,v10,v9,v8,v2,v7,v4,v5,v12,v3,v6
    end
end)

# block kernel 3
# arguments: #new_rank#21995 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22004 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #G_nonfill#22009 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #new_rank_last#22006 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#22005 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#22010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_new#22007 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#22008 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#22003 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #G_nonfill#22009, #condition#22003, #new_rank#21995, #new_rank_last#22006, #weight_prev#22004, G, degree, iter, max_iter, rank, teleport, tolerance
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
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = 1
        v20 = 1
        v22 = 1
        v23 = 1
        v26 = 1
        v28 = 1
        v29 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_368307a0328d46aa84d76c606d960446(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v22,v23,v26,v28,v29,v31)
        v11 .= 0.0
        for v32 = 1:v18
            v11[v32] <<Finch.initwrite(0.0)>>= (v0[v32] / v1[v32])
        end
        v12 .= false
        for v33 = 1:v20
            if !isequal((abs((v2[v33] - v11[v33])) > (0.0001 * abs(v2[v33]))),false)
                v12[v33] <<Finch.initwrite(false)>>= (abs((v2[v33] - v11[v33])) > (0.0001 * abs(v2[v33])))
            end
        end
        for v34 = 1:v28
            if v12[v34]
                v2[v34] := v11[v34]
            end
        end
        v13 .= false
        for v35 = 1:v28
            if !isequal(v12[v35],false)
                for v36 = 1:v22
                    if !isequal(Finch.and(v12[v35],v3[v36,v35]),false)
                        v13[v36] |= Finch.and(v12[v35],v3[v36,v35])
                    end
                end
            end
        end
        v14 .= 0.0
        for v37 = 1:v23
            if !isequal(v11[v37],0.0)
                for v38 = 1:v29
                    v14[v38] += (ifelse(v13[Finch.follow(v38)],1,0) * v4[v38,v37] * v11[v37])
                end
            end
        end
        v15 .= 0.0
        for v39 = 1:v29
            v15[v39] <<Finch.initwrite(0.0)>>= ifelse(v13[v39],v14[v39],v5[v39])
        end
        v0 .= 0.0
        for v40 = 1:v31
            v0[v40] <<Finch.initwrite(0.0)>>= (v15[v40] + v6[])
        end
        v16 .= 0.0
        for v41 = 1:v26
            v16[] += abs((v7[v41] - v0[v41]))
        end
        v7 .= 0.0
        for v42 = 1:v18
            v7[v42] <<Finch.initwrite(0.0)>>= v0[v42]
        end
        v8[] += 1
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= Finch.and((v8[] < v9[]),(v16[] > v10[]))
        return v3,v17,v0,v15,v2,v4,v1,v8,v9,v7,v6,v10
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
glam_alloc_6(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))

function pagerank(G, damping, tolerance, max_iter)
    local _init_arg_21997, rank, degree, _degree_21993, teleport, _rank_21994, rank_diff, iter, _condition_22003, weight, new_rank, _new_rank_21995, _G_nonfill_22009, _new_rank_last_22006, _weight_prev_22004, _active_22005, _active_result_22010, _new_rank_new_22007, _new_rank_merged_22008
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_21997 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_21997, G, damping, max_iter, tolerance, ) = kernel_1f815bf5f46c4fab8653b4e7df09d6b9(G, damping, max_iter, tolerance, _init_arg_21997)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_21997[]))), Int(_init_arg_21997[])))
    _init_arg_21997 = glam_release!(_init_arg_21997, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    _degree_21993 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_21994 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_22003 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_22003, _degree_21993, _rank_21994, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_5574ee5d2be2424193cde0252ebd7013(G, damping, rank, max_iter, tolerance, degree, _degree_21993, teleport, _rank_21994, rank_diff, iter, _condition_22003, finch_size(G, 0), finch_size(G, 1), finch_size(rank, 0), finch_size(degree, 0), finch_size(_degree_21993, 0), finch_size(_rank_21994, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_22003[]
        _condition_22003 = glam_release!(_condition_22003, glam_args)
        rank = glam_release!(rank, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_21994, 0), ))
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_21994, 0), ))
        _new_rank_21995 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_21994, 0), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_21994, 0), ))
        _condition_22003 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _G_nonfill_22009 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_rank_21994, 0), finch_size(_rank_21994, 0), ))
        (_G_nonfill_22009, _condition_22003, _new_rank_21995, _new_rank_last_22006, _weight_prev_22004, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_974124bf12854abdb0cbab4d3ce9a0de(_rank_21994, _degree_21993, G, teleport, iter, max_iter, tolerance, degree, weight, new_rank, _new_rank_21995, rank_diff, rank, _condition_22003, _G_nonfill_22009, finch_size(_rank_21994, 0), finch_size(G, 0), finch_size(G, 1), finch_size(new_rank, 0), finch_size(_new_rank_21995, 0))
        _degree_21993 = glam_release!(_degree_21993, glam_args)
        _rank_21994 = glam_release!(_rank_21994, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        while _condition_22003[]
            _condition_22003 = glam_release!(_condition_22003, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_21995, 0), ))
            _active_22005 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_21995, 0), ))
            _active_result_22010 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_21995, 0), ))
            _new_rank_new_22007 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_21995, 0), ))
            _new_rank_merged_22008 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_21995, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_22003 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(_new_rank_last_22006, glam_args)
            (_G_nonfill_22009, _condition_22003, _new_rank_21995, _new_rank_last_22006, _weight_prev_22004, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_368307a0328d46aa84d76c606d960446(_new_rank_21995, degree, _weight_prev_22004, _G_nonfill_22009, G, _new_rank_last_22006, teleport, rank, iter, max_iter, tolerance, weight, _active_22005, _active_result_22010, _new_rank_new_22007, _new_rank_merged_22008, rank_diff, _condition_22003, finch_size(_new_rank_21995, 0), finch_size(_weight_prev_22004, 0), finch_size(_G_nonfill_22009, 1), finch_size(G, 0), finch_size(rank, 0), finch_size(_active_22005, 0), finch_size(_active_result_22010, 0), finch_size(_new_rank_merged_22008, 0))
            _active_22005 = glam_release!(_active_22005, glam_args)
            _active_result_22010 = glam_release!(_active_result_22010, glam_args)
            _new_rank_new_22007 = glam_release!(_new_rank_new_22007, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
            weight = glam_release!(weight, glam_args)
        end
        _condition_22003 = glam_release!(_condition_22003, glam_args)
        break
    end
    _condition_22003 = glam_release!(_condition_22003, glam_args)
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
