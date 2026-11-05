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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#22175 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#22175, G, damping, max_iter, tolerance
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#22171 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#22172 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22181 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#22181, #degree#22171, #rank#22172, G, degree, iter, max_iter, rank, teleport, tolerance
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
# arguments: #rank#22172 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#22171 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#22173 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#22181 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#22181, #new_rank#22173, #new_rank_last#22184, #weight_prev#22182, G, degree, iter, max_iter, rank, teleport, tolerance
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
        v14 = 1
        v16 = 1
        v17 = 1
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_f4b93f341c4941d696ae617cb3130e13(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16,v17,v20,v21)
        v8 .= 0.0
        for v23 = 1:v14
            v8[v23] <<Finch.initwrite(0.0)>>= (v0[v23] / v1[v23])
        end
        v9 .= 0.0
        for v24 = 1:v16
            if !isequal(v8[v24],0.0)
                for v25 = 1:v17
                    v9[v25] += (v2[v25,v24] * v8[v24])
                end
            end
        end
        v10 .= 0.0
        for v26 = 1:v20
            v10[v26] <<Finch.initwrite(0.0)>>= (v9[v26] + v3[])
        end
        v11 .= 0.0
        for v27 = 1:v14
            v11[] += abs((v0[v27] - v10[v27]))
        end
        v12 .= 0.0
        for v28 = 1:v21
            v12[v28] <<Finch.initwrite(0.0)>>= v10[v28]
        end
        v4[] += 1
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= Finch.and((v4[] < v5[]),(v11[] > v6[]))
        return v13,v10,v9,v8,v2,v7,v4,v5,v12,v3,v6
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_T#22190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#22181 :: FiberTensorFType(ElementLevelFType(fv=False)), #new_rank#22173 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#22184 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#22187 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: #G_T#22190, #G_nonfill#22187, #G_stored#22193, #condition#22181, #new_rank#22173, #new_rank_last#22184, #weight_prev#22182, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_fb0c0080329c467d9f5911f55e308e88(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        for v25 = 1:v14
            for v26 = 1:v15
                if !isequal(!isequal(v0[v26,v25],0),false)
                    v13[v26,v25] <<Finch.initwrite(false)>>= !isequal(v0[v26,v25],0)
                end
            end
        end
        return v1,v13,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 4
# arguments: #new_rank#22173 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #G_nonfill#22187 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22190_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#22184 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#22183 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active_result#22188 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#22190_stored#22192, #G_T#22190, #G_nonfill#22187, #G_stored#22193, #active_result#22188, #new_rank_last#22184, #weight_prev#22182, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v19 = 1
        v21 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_f577759ba3c24026b73384cda2b68f8d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19,v21,v29)
        v14 .= 0.0
        for v31 = 1:v17
            v14[v31] <<Finch.initwrite(0.0)>>= (v0[v31] / v1[v31])
        end
        v15 .= false
        for v32 = 1:v19
            if !isequal((abs((v2[v32] - v14[v32])) > (0.0001 * abs(v2[v32]))),false)
                v15[v32] <<Finch.initwrite(false)>>= (abs((v2[v32] - v14[v32])) > (0.0001 * abs(v2[v32])))
            end
        end
        for v33 = 1:v29
            if v15[v33]
                v2[v33] := v14[v33]
            end
        end
        v16 .= false
        for v34 = 1:v29
            if !isequal(v15[v34],false)
                for v35 = 1:v21
                    if !isequal(Finch.and(v15[v34],v3[v35,v34]),false)
                        v16[v35] |= Finch.and(v15[v34],v3[v35,v34])
                    end
                end
            end
        end
        return v4,v5,v3,v6,v16,v7,v2,v8,v1,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 5
# arguments: ##active_result#22188_stored#22191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#22190_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#22187 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#22188 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_last#22184 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#22195 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#22196 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22190_stored#22192, #G_T#22190, #G_nonfill#22187, #G_stored#22193, #active_result#22188, #new_rank_last#22184, #push_pull_condition#22196, #weight_prev#22182, G, degree, iter, max_iter, rank, teleport, tolerance, weight
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_31ce6a73b2b04967b167f681d099eabe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0.0
        v16[] <<Finch.initwrite(0.0)>>= (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1))
        v17 .= 0.0
        v17[] <<Finch.initwrite(0.0)>>= (max(min(finch_size(v4,0),finch_size(v3,0)),1) * max(min(v0[],v5[]),1))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v16[] <= v17[])
        return v2,v1,v6,v5,v7,v8,v18,v9,v4,v10,v11,v12,v13,v14,v15,v3
    end
end)

# block kernel 6
# arguments: #active_result#22188 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#22190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22190_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#22187 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#22184 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#22185 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #short_circuit#22433 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#22190_stored#22192, #G_T#22190, #G_nonfill#22187, #G_stored#22193, #active_result#22188, #new_rank_last#22184, #new_rank_new#22185, #weight_prev#22182, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v16 = Finch.ShortCircuitScalar{0.0, Float64}()
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_d9c510a778dc43b89c80a9f7daddf7c4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= 0.0
        for v30 = 1:v17
            if !isequal(v0[v30],false)
                v16 .= 0.0
                for v31 = 1:v19
                    v16[] += (ifelse(v0[v30],1,0) * v1[v31,v30] * v2[v31])
                end
                v15[v30] += v16[]
            end
        end
        return v3,v1,v4,v5,v0,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 7
# arguments: #active_result#22188 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##G_T#22190_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22187 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_last#22184 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#22182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#22185 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##G_T#22190_stored#22192, #G_T#22190, #G_nonfill#22187, #G_stored#22193, #active_result#22188, #new_rank_last#22184, #new_rank_new#22185, #weight_prev#22182, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_c1f0ee351b51483da20dee708bd0ee44(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= 0.0
        for v29 = 1:v17
            if !isequal(v2[v29],0.0)
                for v30 = 1:v16
                    v15[v30] += (ifelse(v0[Finch.follow(v30)],1,0) * v1[v30,v29] * v2[v29])
                end
            end
        end
        return v3,v4,v5,v6,v0,v7,v15,v8,v1,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 8
# arguments: #active_result#22188 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_new#22185 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#22184 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#22190_stored#22192 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#22190 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_nonfill#22187 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#22193 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #weight_prev#22182 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#22186 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#22173 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#22181 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#22190_stored#22192, #G_T#22190, #G_nonfill#22187, #G_stored#22193, #condition#22181, #new_rank#22173, #new_rank_last#22184, #weight_prev#22182, G, degree, iter, max_iter, rank, teleport, tolerance
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = 1
        v22 = 1
        v31 = 1
        v32 = 1
    Finch.@finch_kernel function kernel_b67a4e73e5bc4b99a835ee59f8a5d70c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v22,v31,v32)
        v15 .= 0.0
        for v33 = 1:v19
            v15[v33] <<Finch.initwrite(0.0)>>= ifelse(v0[v33],v1[v33],v2[v33])
        end
        v16 .= 0.0
        for v34 = 1:v31
            v16[v34] <<Finch.initwrite(0.0)>>= (v15[v34] + v3[])
        end
        v17 .= 0.0
        for v35 = 1:v22
            v17[] += abs((v4[v35] - v16[v35]))
        end
        v4 .= 0.0
        for v36 = 1:v32
            v4[v36] <<Finch.initwrite(0.0)>>= v16[v36]
        end
        v5[] += 1
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= Finch.and((v5[] < v6[]),(v17[] > v7[]))
        return v8,v9,v10,v11,v18,v16,v15,v12,v13,v14,v5,v6,v4,v3,v7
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
    local _init_arg_22175, rank, degree, _degree_22171, teleport, _rank_22172, rank_diff, iter, _condition_22181, weight, new_rank, _new_rank_22173, _new_rank_last_22184, _weight_prev_22182, _G_T_22190, _G_stored_22193, _G_nonfill_22187, __G_T_22190_stored_22192, _active_22183, _active_result_22188, __active_result_22188_stored_22191, _push_pull_cost_22194, _push_pull_cost_22195, _push_pull_condition_22196, _new_rank_new_22185, _short_circuit_22433, _new_rank_merged_22186
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_22175 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_22175, G, damping, max_iter, tolerance, ) = kernel_1f815bf5f46c4fab8653b4e7df09d6b9(G, damping, max_iter, tolerance, _init_arg_22175)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_22175[]))), Int(_init_arg_22175[])))
    _init_arg_22175 = glam_release!(_init_arg_22175, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    _degree_22171 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_22172 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_22181 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_22181, _degree_22171, _rank_22172, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_5574ee5d2be2424193cde0252ebd7013(G, damping, rank, max_iter, tolerance, degree, _degree_22171, teleport, _rank_22172, rank_diff, iter, _condition_22181, finch_size(G, 0), finch_size(G, 1), finch_size(rank, 0), finch_size(degree, 0), finch_size(_degree_22171, 0), finch_size(_rank_22172, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_22181[]
        _condition_22181 = glam_release!(_condition_22181, glam_args)
        rank = glam_release!(rank, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_22172, 0), ))
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_22172, 0), ))
        _new_rank_22173 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_22172, 0), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_22172, 0), ))
        _condition_22181 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_condition_22181, _new_rank_22173, _new_rank_last_22184, _weight_prev_22182, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_f4b93f341c4941d696ae617cb3130e13(_rank_22172, _degree_22171, G, teleport, iter, max_iter, tolerance, degree, weight, new_rank, _new_rank_22173, rank_diff, rank, _condition_22181, finch_size(_rank_22172, 0), finch_size(G, 0), finch_size(G, 1), finch_size(new_rank, 0), finch_size(_new_rank_22173, 0))
        _degree_22171 = glam_release!(_degree_22171, glam_args)
        _rank_22172 = glam_release!(_rank_22172, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        _G_T_22190 = glam_transpose(G, (1, 0,))
        _G_stored_22193 = glam_dimension_size(G, 1)
        _G_nonfill_22187 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), finch_size(G, 1), ))
        (_G_T_22190, _G_nonfill_22187, _G_stored_22193, _condition_22181, _new_rank_22173, _new_rank_last_22184, _weight_prev_22182, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_fb0c0080329c467d9f5911f55e308e88(G, _G_T_22190, _G_stored_22193, _condition_22181, _new_rank_22173, _new_rank_last_22184, _weight_prev_22182, degree, iter, max_iter, rank, teleport, tolerance, _G_nonfill_22187, finch_size(G, 0), finch_size(G, 1))
        __G_T_22190_stored_22192 = glam_dimension_size(_G_T_22190, 1)
        while _condition_22181[]
            _condition_22181 = glam_release!(_condition_22181, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_22173, 0), ))
            _active_22183 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_22173, 0), ))
            _active_result_22188 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_nonfill_22187, 1), ))
            (__G_T_22190_stored_22192, _G_T_22190, _G_nonfill_22187, _G_stored_22193, _active_result_22188, _new_rank_last_22184, _weight_prev_22182, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_f577759ba3c24026b73384cda2b68f8d(_new_rank_22173, degree, _weight_prev_22182, _G_nonfill_22187, __G_T_22190_stored_22192, _G_T_22190, _G_stored_22193, _new_rank_last_22184, G, iter, max_iter, rank, teleport, tolerance, weight, _active_22183, _active_result_22188, finch_size(_new_rank_22173, 0), finch_size(_weight_prev_22182, 0), finch_size(_G_nonfill_22187, 1), finch_size(_active_22183, 0))
            _active_22183 = glam_release!(_active_22183, glam_args)
            _new_rank_22173 = glam_release!(_new_rank_22173, glam_args)
            __active_result_22188_stored_22191 = glam_dimension_size(_active_result_22188, 0)
            _push_pull_cost_22194 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _push_pull_cost_22195 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _push_pull_condition_22196 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_22190_stored_22192, _G_T_22190, _G_nonfill_22187, _G_stored_22193, _active_result_22188, _new_rank_last_22184, _push_pull_condition_22196, _weight_prev_22182, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_31ce6a73b2b04967b167f681d099eabe(__active_result_22188_stored_22191, _G_T_22190, __G_T_22190_stored_22192, weight, G, _G_stored_22193, _G_nonfill_22187, _active_result_22188, _new_rank_last_22184, _weight_prev_22182, degree, iter, max_iter, rank, teleport, tolerance, _push_pull_cost_22194, _push_pull_cost_22195, _push_pull_condition_22196)
            __active_result_22188_stored_22191 = glam_release!(__active_result_22188_stored_22191, glam_args)
            _push_pull_cost_22194 = glam_release!(_push_pull_cost_22194, glam_args)
            _push_pull_cost_22195 = glam_release!(_push_pull_cost_22195, glam_args)
            if _push_pull_condition_22196[]
                _push_pull_condition_22196 = glam_release!(_push_pull_condition_22196, glam_args)
                _new_rank_new_22185 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_22188, 0), ))
                _short_circuit_22433 = Finch.ShortCircuitScalar{0.0, Float64}()
                (__G_T_22190_stored_22192, _G_T_22190, _G_nonfill_22187, _G_stored_22193, _active_result_22188, _new_rank_last_22184, _new_rank_new_22185, _weight_prev_22182, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_d9c510a778dc43b89c80a9f7daddf7c4(_active_result_22188, _G_T_22190, weight, __G_T_22190_stored_22192, _G_nonfill_22187, _G_stored_22193, _new_rank_last_22184, _weight_prev_22182, G, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_22185, _short_circuit_22433, finch_size(_active_result_22188, 0), finch_size(_G_T_22190, 1))
                _short_circuit_22433 = glam_release!(_short_circuit_22433, glam_args)
                weight = glam_release!(weight, glam_args)
            else
                _push_pull_condition_22196 = glam_release!(_push_pull_condition_22196, glam_args)
                _new_rank_new_22185 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_22188, 0), ))
                (__G_T_22190_stored_22192, _G_T_22190, _G_nonfill_22187, _G_stored_22193, _active_result_22188, _new_rank_last_22184, _new_rank_new_22185, _weight_prev_22182, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_c1f0ee351b51483da20dee708bd0ee44(_active_result_22188, G, weight, __G_T_22190_stored_22192, _G_T_22190, _G_nonfill_22187, _G_stored_22193, _new_rank_last_22184, _weight_prev_22182, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_22185, finch_size(_active_result_22188, 0), finch_size(G, 0))
                weight = glam_release!(weight, glam_args)
            end
            _new_rank_merged_22186 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_22188, 0), ))
            _new_rank_22173 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_22188, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_22181 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(_new_rank_last_22184, glam_args)
            (__G_T_22190_stored_22192, _G_T_22190, _G_nonfill_22187, _G_stored_22193, _condition_22181, _new_rank_22173, _new_rank_last_22184, _weight_prev_22182, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_b67a4e73e5bc4b99a835ee59f8a5d70c(_active_result_22188, _new_rank_new_22185, _new_rank_last_22184, teleport, rank, iter, max_iter, tolerance, __G_T_22190_stored_22192, _G_T_22190, _G_nonfill_22187, _G_stored_22193, _weight_prev_22182, G, degree, _new_rank_merged_22186, _new_rank_22173, rank_diff, _condition_22181, finch_size(_active_result_22188, 0), finch_size(rank, 0), finch_size(_new_rank_merged_22186, 0), finch_size(_new_rank_22173, 0))
            _active_result_22188 = glam_release!(_active_result_22188, glam_args)
            _new_rank_new_22185 = glam_release!(_new_rank_new_22185, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
        end
        _condition_22181 = glam_release!(_condition_22181, glam_args)
        break
    end
    _condition_22181 = glam_release!(_condition_22181, glam_args)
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
