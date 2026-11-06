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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#33725 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#33725, G, damping, max_iter, tolerance
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
    Finch.@finch_kernel function kernel_7ec720f02c3a4563a46835777f633dc6(v0,v1,v2,v3,v4)
        v4[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), damping :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#33721 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#33722 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), iter :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#33731 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#33731, #degree#33721, #rank#33722, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_2431edeccdea4d039b959544512e7300(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v5 .= 0.0
        for v18 = 1:v12
            for v19 = 1:v13
                v5[v18] += v0[v19,v18]
            end
        end
        for v20 = 1:v15
            v6[v20] <<Finch.initwrite(0.0)>>= (max(v5[v20],1) / v1[])
        end
        v5 .= 0.0
        for v21 = 1:v16
            v5[v21] <<Finch.initwrite(0.0)>>= v6[v21]
        end
        v7[] <<Finch.initwrite(0.0)>>= ((1.0 - v1[]) / finch_size(v0,0))
        for v22 = 1:v14
            v2[v22] <<Finch.initwrite(0.0)>>= 1.0
        end
        for v23 = 1:v14
            v8[v23] <<Finch.initwrite(0.0)>>= (v2[v23] / finch_size(v0,0))
        end
        v2 .= 0.0
        for v24 = 1:v17
            v2[v24] <<Finch.initwrite(0.0)>>= v8[v24]
        end
        v9[] <<Finch.initwrite(0.0)>>= 1.0
        v10[] <<Finch.initwrite(0)>>= 0
        v11[] <<Finch.initwrite(false)>>= Finch.and((v10[] < v3[]),(v9[] > v4[]))
        return v11,v6,v8,v0,v5,v10,v3,v2,v7,v4
    end
end)

# block kernel 2
# arguments: #rank#33722 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#33721 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #init_arg#33740 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #degree#33721, #init_arg#33740, #rank#33722, #weight_prev#33732, G, degree, iter, max_iter, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_0cac1461ffa04972b3b2675680e03889(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v16)
        for v18 = 1:v11
            v8[v18] <<Finch.initwrite(0.0)>>= (v0[v18] / v1[v18])
        end
        v9 .= 0.0
        for v19 = 1:v16
            v9[v19] <<Finch.initwrite(0.0)>>= v8[v19]
        end
        v10[] <<Finch.initwrite(0)>>= finch_size(v8,0)
        return v1,v10,v0,v9,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), #rank#33722 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #degree#33721 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), new_rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#33723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #condition#33731 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#33739 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#33733, #condition#33731, #degree#33721, #init_arg#33739, #new_rank#33723, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_23ddf7fe931c44599f81eebfa8eaa33b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20,v25,v26)
        v11 .= 0.0
        for v28 = 1:v17
            if !isequal(v1[v28],0.0)
                for v29 = 1:v18
                    v11[v29] += (v0[v29,v28] * v1[v28])
                end
            end
        end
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
        v15[] <<Finch.initwrite(false)>>= Finch.and((v4[] < v5[]),(v13[] > v6[]))
        v16[] <<Finch.initwrite(0)>>= finch_size(v12,0)
        return v7,v15,v8,v16,v12,v11,v9,v0,v10,v4,v5,v14,v2,v6
    end
end)

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#33731 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#33721 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#33723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#33742 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_nonfill#33737, #active#33733, #condition#33731, #degree#33721, #init_arg#33742, #new_rank#33723, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_031aaa21263b45ba89f39c49ef44cd8b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= false
        for v28 = 1:v16
            for v29 = 1:v17
                if !isequal(!isequal(v0[v29,v28],0),false)
                    v14[v29,v28] <<Finch.initwrite(false)>>= !isequal(v0[v29,v28],0)
                end
            end
        end
        v15[] <<Finch.initwrite(0)>>= finch_size(v1,0)
        return v14,v2,v3,v4,v15,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 5
# arguments: #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#33731 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#33721 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#33723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#33750 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #condition#33731, #degree#33721, #init_arg#33750, #new_rank#33723, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_ff3f9a793b5d46f4bdc0c3fc4d4778c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] <<Finch.initwrite(false)>>= true
        v16[] <<Finch.initwrite(0)>>= finch_size(v0,0)
        return v1,v15,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 6
# arguments: ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #condition#33731 :: FiberTensorFType(ElementLevelFType(fv=False)), #degree#33721 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#33723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #condition#33731, #degree#33721, #new_rank#33723, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_0b2de341e5aa454b98ad760e85615983(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] <<Finch.initwrite(false)>>= true
        return v0,v16,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 7
# arguments: #new_rank#33723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #degree#33721 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_new#33735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#33736 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#33731 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #active#33733, #active_result#33738, #condition#33731, #new_rank#33723, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_963d6a1d61674dc6a78463805cc03ed7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v25,v27,v28,v31,v36,v37,v39)
        for v40 = 1:v23
            v16[v40] <<Finch.initwrite(0.0)>>= (v0[v40] / v1[v40])
        end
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
        for v47 = 1:v37
            v20[v47] <<Finch.initwrite(0.0)>>= ifelse(v18[v47],v19[v47],v5[v47])
        end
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
        v22[] <<Finch.initwrite(false)>>= Finch.and((v8[] < v9[]),(v21[] > v10[]))
        return v11,v12,v13,v14,v3,v17,v18,v22,v0,v20,v2,v4,v15,v8,v9,v7,v6,v10
    end
end)

# block kernel 8
# arguments: #new_rank#33723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_960fc3dfc9434c128e0fc5a0182cace5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v32 = 1:v18
            v17[v32] <<Finch.initwrite(0.0)>>= (v0[v32] / v1[v32])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 9
# arguments: #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#33733_nnz#33754 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#33733_use_dense#33752 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#33733_to_sparse#33753 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#33733_alt#33749, ##active#33733_to_sparse#33753, ##active#33733_use_dense#33752, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_b05d7d3dee7c4e6fad324e2d33984e33(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v31)
        for v32 = 1:v19
            v15[v32] <<Finch.initwrite(false)>>= (abs((v0[v32] - v1[v32])) > (0.0001 * abs(v0[v32])))
        end
        v16 .= 0
        for v33 = 1:v31
            v16[] += !isequal(v15[v33],false)
        end
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * finch_size(v15,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v18,v17,v3,v4,v5,v15,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

# block kernel 10
# arguments: #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#33733_use_dense#33752 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#33733_alt#33749, ##active#33733_use_dense#33752, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_fe99b254704441a09c234c99aaa47d0c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#33733_alt#33749, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_fbf23bd45110422db1c4331d949796b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##active#33733_stored#33755 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#33733_use_dense#33752 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#33733_alt#33749, ##active#33733_use_dense#33752, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_cbbfd498b925420098cdd5f722702803(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 13
# arguments: ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_use_dense#33752 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#33733_alt#33749, ##active#33733_use_dense#33752, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_bec60470ccf542e888d5eee43be6eb6e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= false
        for v30 = 1:v17
            v16[v30] <<Finch.initwrite(false)>>= v0[v30]
        end
        return v0,v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 14
# arguments: ##active#33733_use_dense#33752 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active#33733_use_dense#33752, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_d382e868feb94b758a5dc04ffb79c51a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v17,v0,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 15
# arguments: #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_675f64467da34525b4d62106b2b1fec6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v30 = 1:v17
            if v0[v30]
                v2[v30] := v1[v30]
            end
        end
        return v3,v4,v5,v6,v7,v0,v8,v9,v2,v10,v11,v12,v13,v14,v15,v16,v1
    end
end)

# block kernel 16
# arguments: #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_nnz#33746 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#33738_use_dense#33744 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_to_sparse#33745 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_to_sparse#33745, ##active_result#33738_use_dense#33744, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_5b0513bdb6e44bd29d38b593cb033aba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v31)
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
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * finch_size(v15,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v18,v17,v1,v0,v15,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 17
# arguments: #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_use_dense#33744 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_use_dense#33744, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_dfaf1d15f2a949d6ae94eaaa8dc9a475(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_27732f5e90d943b1b185e4bc9e8718f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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
# arguments: ##active_result#33738_stored#33747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#33738_use_dense#33744 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_use_dense#33744, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_e1f565ca9de04cc994d381eacc82d582(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] <<Finch.initwrite(false)>>= (v0[] > (0.1 * finch_size(v1,0)))
        return v2,v3,v1,v17,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 20
# arguments: ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_use_dense#33744 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_use_dense#33744, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_20398de47e1e49de8150ceab86db0732(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= false
        for v30 = 1:v17
            v16[v30] <<Finch.initwrite(false)>>= v0[v30]
        end
        return v1,v2,v0,v3,v4,v5,v16,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 21
# arguments: ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_46fcc011b3f644b096663e7f37c1703f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v30 = 1:v17
            if v0[v30]
                v2[v30] := v1[v30]
            end
        end
        return v0,v3,v4,v5,v6,v7,v8,v9,v2,v10,v11,v12,v13,v14,v15,v16,v1
    end
end)

# block kernel 22
# arguments: ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_nnz#33746 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active_result#33738_use_dense#33744 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_to_sparse#33745 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_to_sparse#33745, ##active_result#33738_use_dense#33744, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_2365c3612d034f9796cfeca72db093a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21,v31)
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
        v17[] <<Finch.initwrite(false)>>= (v16[] > (0.1 * finch_size(v15,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v0,v2,v3,v18,v17,v1,v4,v15,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 23
# arguments: #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_use_dense#33744 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_use_dense#33744, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_dfaf1d15f2a949d6ae94eaaa8dc9a475

# block kernel 24
# arguments: ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_c5ba843261424459ac27f5e8de5bcebf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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
# arguments: ##active_result#33738_stored#33747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#33738_use_dense#33744 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_use_dense#33744, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_e1f565ca9de04cc994d381eacc82d582

# block kernel 26
# arguments: ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_use_dense#33744 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_use_dense#33744, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
# reuses kernel_20398de47e1e49de8150ceab86db0732

# block kernel 27
# arguments: ##active_result#33738_use_dense#33744 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, ##active_result#33738_use_dense#33744, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight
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
    Finch.@finch_kernel function kernel_dae96a7dfe48450fad87efe5f8ac6fad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v17,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 28
# arguments: #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#33735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#33736 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_merged#33736, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_73d45d9522a8471fa471b0e27f552721(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= 0.0
        for v34 = 1:v20
            if !isequal(v2[v34],0.0)
                for v35 = 1:v19
                    v17[v35] += (ifelse(v0[v35],1,0) * v1[v35,v34] * v2[v34])
                end
            end
        end
        for v36 = 1:v19
            v18[v36] <<Finch.initwrite(0.0)>>= ifelse(v0[v36],v17[v36],v3[v36])
        end
        return v4,v5,v6,v7,v8,v9,v0,v18,v10,v1,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 29
# arguments: ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), weight :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), #new_rank_new#33735 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_merged#33736 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0)))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #active#33733, #active_result#33738, #new_rank_merged#33736, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_a1c50e22c67d415dae0114209dcab55b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: #new_rank_merged#33736 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), teleport :: FiberTensorFType(ElementLevelFType(fv=0.0)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), iter :: FiberTensorFType(ElementLevelFType(fv=0)), max_iter :: FiberTensorFType(ElementLevelFType(fv=0)), tolerance :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#33733_alt#33749 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active_result#33738_alt#33741 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_nonfill#33737 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #active#33733 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active_result#33738 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #weight_prev#33732 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank_last#33734 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #new_rank#33723 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), rank_diff :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#33731 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#33733_alt#33749, ##active#33733_in_dense#33751, ##active_result#33738_alt#33741, ##active_result#33738_in_dense#33743, #G_nonfill#33737, #active#33733, #active_result#33738, #condition#33731, #new_rank#33723, #new_rank_last#33734, #weight_prev#33732, G, degree, iter, max_iter, rank, teleport, tolerance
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
    Finch.@finch_kernel function kernel_a8e51af24da84a8dadde2fa901584efe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v33)
        v16 .= 0.0
        for v34 = 1:v20
            v16[v34] <<Finch.initwrite(0.0)>>= v0[v34]
        end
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
        v19[] <<Finch.initwrite(false)>>= Finch.and((v3[] < v4[]),(v18[] > v5[]))
        return v6,v7,v8,v9,v10,v11,v12,v19,v17,v16,v13,v14,v15,v3,v4,v2,v1,v5
    end
end)

# block kernel 31
# arguments: ##active_result#33738_in_dense#33743 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active_result#33738_in_alt#33748 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#33733_in_dense#33751, ##active_result#33738_in_alt#33748, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_445913f2e1a948a3b5c5baf87b643ace(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 32
# arguments: ##active#33733_in_dense#33751 :: FiberTensorFType(ElementLevelFType(fv=False)), rank :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), ##active#33733_in_alt#33756 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#33733_in_alt#33756, rank
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c98d54f1ed3948b3b3630a2f9c3e19de(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))

function pagerank(G, damping, tolerance, max_iter)
    local _init_arg_33725, rank, degree, _degree_33721, teleport, _rank_33722, rank_diff, iter, _condition_33731, weight, _weight_prev_33732, _init_arg_33740, _active_33733, new_rank, _new_rank_33723, _init_arg_33739, _new_rank_last_33734, _active_result_33738, _G_nonfill_33737, _init_arg_33742, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _init_arg_33750, __active_33733_alt_33749, __active_33733_in_dense_33751, _new_rank_new_33735, _new_rank_merged_33736, __active_33733_nnz_33754, __active_33733_use_dense_33752, __active_33733_to_sparse_33753, __active_33733_stored_33755, __active_result_33738_nnz_33746, __active_result_33738_use_dense_33744, __active_result_33738_to_sparse_33745, __active_result_33738_stored_33747, __active_result_33738_in_alt_33748, __active_33733_in_alt_33756
    glam_args = (G, damping, tolerance, max_iter, )
    _init_arg_33725 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_33725, G, damping, max_iter, tolerance, ) = kernel_7ec720f02c3a4563a46835777f633dc6(G, damping, max_iter, tolerance, _init_arg_33725)
    rank = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_33725[]))), Int(_init_arg_33725[])))
    _init_arg_33725 = glam_release!(_init_arg_33725, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    _degree_33721 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    teleport = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _rank_33722 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(rank, 0), ))
    rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    iter = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_33731 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_33731, _degree_33721, _rank_33722, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_2431edeccdea4d039b959544512e7300(G, damping, rank, max_iter, tolerance, degree, _degree_33721, teleport, _rank_33722, rank_diff, iter, _condition_33731, finch_size(G, 0), finch_size(G, 1), finch_size(rank, 0), finch_size(degree, 0), finch_size(_degree_33721, 0), finch_size(_rank_33722, 0))
    rank_diff = glam_release!(rank_diff, glam_args)
    while _condition_33731[]
        _condition_33731 = glam_release!(_condition_33731, glam_args)
        weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_33722, 0), ))
        _weight_prev_33732 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_rank_33722, 0), ))
        _init_arg_33740 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_degree_33721, _init_arg_33740, _rank_33722, _weight_prev_33732, G, degree, iter, max_iter, teleport, tolerance, weight, ) = kernel_0cac1461ffa04972b3b2675680e03889(_rank_33722, _degree_33721, G, degree, iter, max_iter, teleport, tolerance, weight, _weight_prev_33732, _init_arg_33740, finch_size(_rank_33722, 0), finch_size(weight, 0))
        rank = glam_release!(rank, glam_args)
        _active_33733 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_33740[]))), Int(_init_arg_33740[])))
        _init_arg_33740 = glam_release!(_init_arg_33740, glam_args)
        new_rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _new_rank_33723 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        rank = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
        _condition_33731 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_33739 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_active_33733, _condition_33731, _degree_33721, _init_arg_33739, _new_rank_33723, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_23ddf7fe931c44599f81eebfa8eaa33b(G, weight, teleport, _rank_33722, iter, max_iter, tolerance, _active_33733, _degree_33721, _weight_prev_33732, degree, new_rank, _new_rank_33723, rank_diff, rank, _condition_33731, _init_arg_33739, finch_size(G, 0), finch_size(G, 1), finch_size(_rank_33722, 0), finch_size(new_rank, 0), finch_size(_new_rank_33723, 0))
        _rank_33722 = glam_release!(_rank_33722, glam_args)
        rank_diff = glam_release!(rank_diff, glam_args)
        weight = glam_release!(weight, glam_args)
        _active_result_33738 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_33739[]))), Int(_init_arg_33739[])))
        _init_arg_33739 = glam_release!(_init_arg_33739, glam_args)
        _G_nonfill_33737 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 0), finch_size(G, 1), ))
        _init_arg_33742 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_G_nonfill_33737, _active_33733, _condition_33731, _degree_33721, _init_arg_33742, _new_rank_33723, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_031aaa21263b45ba89f39c49ef44cd8b(G, _active_result_33738, _active_33733, _condition_33731, _degree_33721, _new_rank_33723, _new_rank_last_33734, _weight_prev_33732, degree, iter, max_iter, rank, teleport, tolerance, _G_nonfill_33737, _init_arg_33742, finch_size(G, 0), finch_size(G, 1))
        _active_result_33738 = glam_release!(_active_result_33738, glam_args)
        __active_result_33738_alt_33741 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_33742[]))), Int(_init_arg_33742[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_33742[])), Finch.PlusOneVector(Int64[])))
        _init_arg_33742 = glam_release!(_init_arg_33742, glam_args)
        __active_result_33738_in_dense_33743 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_33750 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _condition_33731, _degree_33721, _init_arg_33750, _new_rank_33723, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_ff3f9a793b5d46f4bdc0c3fc4d4778c2(_active_33733, __active_result_33738_alt_33741, _G_nonfill_33737, _condition_33731, _degree_33721, _new_rank_33723, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, __active_result_33738_in_dense_33743, _init_arg_33750)
        _active_33733 = glam_release!(_active_33733, glam_args)
        __active_33733_alt_33749 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_33750[]))), Int(_init_arg_33750[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_33750[])), Finch.PlusOneVector(Int64[])))
        _init_arg_33750 = glam_release!(_init_arg_33750, glam_args)
        __active_33733_in_dense_33751 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _condition_33731, _degree_33721, _new_rank_33723, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_0b2de341e5aa454b98ad760e85615983(__active_33733_alt_33749, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _condition_33731, _degree_33721, _new_rank_33723, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, __active_33733_in_dense_33751)
        while _condition_33731[]
            _condition_33731 = glam_release!(_condition_33731, glam_args)
            weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_33723, 0), ))
            _active_33733 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_33723, 0), ))
            _active_result_33738 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_new_rank_33723, 0), ))
            _new_rank_new_33735 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_33723, 0), ))
            _new_rank_merged_33736 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_33723, 0), ))
            rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _condition_33731 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            glam_release!(_new_rank_last_33734, glam_args)
            (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _condition_33731, _new_rank_33723, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_963d6a1d61674dc6a78463805cc03ed7(_new_rank_33723, _degree_33721, _weight_prev_33732, _G_nonfill_33737, G, _new_rank_last_33734, teleport, rank, iter, max_iter, tolerance, __active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, degree, weight, _active_33733, _active_result_33738, _new_rank_new_33735, _new_rank_merged_33736, rank_diff, _condition_33731, finch_size(_new_rank_33723, 0), finch_size(_weight_prev_33732, 0), finch_size(_G_nonfill_33737, 1), finch_size(G, 0), finch_size(rank, 0), finch_size(_active_33733, 0), finch_size(_active_result_33738, 0), finch_size(_new_rank_merged_33736, 0))
            _degree_33721 = glam_release!(_degree_33721, glam_args)
            _new_rank_new_33735 = glam_release!(_new_rank_new_33735, glam_args)
            rank_diff = glam_release!(rank_diff, glam_args)
            weight = glam_release!(weight, glam_args)
            while _condition_33731[]
                _condition_33731 = glam_release!(_condition_33731, glam_args)
                weight = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_33723, 0), ))
                (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_960fc3dfc9434c128e0fc5a0182cace5(_new_rank_33723, degree, __active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, iter, max_iter, rank, teleport, tolerance, weight, finch_size(_new_rank_33723, 0))
                _new_rank_33723 = glam_release!(_new_rank_33723, glam_args)
                if __active_33733_in_dense_33751[]
                    __active_33733_in_dense_33751 = glam_release!(__active_33733_in_dense_33751, glam_args)
                    _active_33733 = glam_release!(_active_33733, glam_args)
                    _active_33733 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_weight_prev_33732, 0), ))
                    __active_33733_nnz_33754 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    __active_33733_use_dense_33752 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_33733_to_sparse_33753 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__active_33733_alt_33749, __active_33733_to_sparse_33753, __active_33733_use_dense_33752, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_b05d7d3dee7c4e6fad324e2d33984e33(_weight_prev_33732, weight, __active_33733_alt_33749, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_result_33738, _new_rank_last_33734, G, degree, iter, max_iter, rank, teleport, tolerance, _active_33733, __active_33733_nnz_33754, __active_33733_use_dense_33752, __active_33733_to_sparse_33753, finch_size(_weight_prev_33732, 0), finch_size(_active_33733, 0))
                    __active_33733_nnz_33754 = glam_release!(__active_33733_nnz_33754, glam_args)
                    if __active_33733_to_sparse_33753[]
                        __active_33733_to_sparse_33753 = glam_release!(__active_33733_to_sparse_33753, glam_args)
                        __active_33733_alt_33749 = glam_release!(__active_33733_alt_33749, glam_args)
                        __active_33733_alt_33749 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_33733, 0), ))
                        (__active_33733_alt_33749, __active_33733_use_dense_33752, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_fe99b254704441a09c234c99aaa47d0c(_active_33733, __active_33733_use_dense_33752, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_33733_alt_33749, finch_size(_active_33733, 0))
                    else
                        __active_33733_to_sparse_33753 = glam_release!(__active_33733_to_sparse_33753, glam_args)
                    end
                else
                    __active_33733_in_dense_33751 = glam_release!(__active_33733_in_dense_33751, glam_args)
                    __active_33733_alt_33749 = glam_release!(__active_33733_alt_33749, glam_args)
                    __active_33733_alt_33749 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_weight_prev_33732, 0), ))
                    (__active_33733_alt_33749, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_fbf23bd45110422db1c4331d949796b3(_weight_prev_33732, weight, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, G, degree, iter, max_iter, rank, teleport, tolerance, __active_33733_alt_33749, finch_size(_weight_prev_33732, 0))
                    __active_33733_stored_33755 = glam_dimension_size(__active_33733_alt_33749, 0)
                    __active_33733_use_dense_33752 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__active_33733_alt_33749, __active_33733_use_dense_33752, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_cbbfd498b925420098cdd5f722702803(__active_33733_stored_33755, __active_33733_alt_33749, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_33733_use_dense_33752)
                    __active_33733_stored_33755 = glam_release!(__active_33733_stored_33755, glam_args)
                    if __active_33733_use_dense_33752[]
                        _active_33733 = glam_release!(_active_33733, glam_args)
                        _active_33733 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_33733_alt_33749, 0), ))
                        (__active_33733_alt_33749, __active_33733_use_dense_33752, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_bec60470ccf542e888d5eee43be6eb6e(__active_33733_alt_33749, __active_33733_use_dense_33752, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_33733, finch_size(__active_33733_alt_33749, 0))
                    end
                end
                __active_33733_in_dense_33751 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_33733_use_dense_33752, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_d382e868feb94b758a5dc04ffb79c51a(__active_33733_use_dense_33752, __active_33733_alt_33749, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_33733_in_dense_33751)
                if __active_33733_use_dense_33752[]
                    __active_33733_use_dense_33752 = glam_release!(__active_33733_use_dense_33752, glam_args)
                    (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_675f64467da34525b4d62106b2b1fec6(_active_33733, weight, _weight_prev_33732, __active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_result_33738, _new_rank_last_33734, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(_active_33733, 0))
                    if __active_result_33738_in_dense_33743[]
                        __active_result_33738_in_dense_33743 = glam_release!(__active_result_33738_in_dense_33743, glam_args)
                        _active_result_33738 = glam_release!(_active_result_33738, glam_args)
                        _active_result_33738 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_nonfill_33737, 1), ))
                        __active_result_33738_nnz_33746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_33738_use_dense_33744 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_33738_to_sparse_33745 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_to_sparse_33745, __active_result_33738_use_dense_33744, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_5b0513bdb6e44bd29d38b593cb033aba(_active_33733, _G_nonfill_33737, __active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_33738, __active_result_33738_nnz_33746, __active_result_33738_use_dense_33744, __active_result_33738_to_sparse_33745, finch_size(_active_33733, 0), finch_size(_G_nonfill_33737, 1), finch_size(_active_result_33738, 0))
                        __active_result_33738_nnz_33746 = glam_release!(__active_result_33738_nnz_33746, glam_args)
                        if __active_result_33738_to_sparse_33745[]
                            __active_result_33738_to_sparse_33745 = glam_release!(__active_result_33738_to_sparse_33745, glam_args)
                            __active_result_33738_alt_33741 = glam_release!(__active_result_33738_alt_33741, glam_args)
                            __active_result_33738_alt_33741 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_33738, 0), ))
                            (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_use_dense_33744, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_dfaf1d15f2a949d6ae94eaaa8dc9a475(_active_result_33738, __active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_use_dense_33744, _G_nonfill_33737, _active_33733, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_33738_alt_33741, finch_size(_active_result_33738, 0))
                        else
                            __active_result_33738_to_sparse_33745 = glam_release!(__active_result_33738_to_sparse_33745, glam_args)
                        end
                    else
                        __active_result_33738_in_dense_33743 = glam_release!(__active_result_33738_in_dense_33743, glam_args)
                        __active_result_33738_alt_33741 = glam_release!(__active_result_33738_alt_33741, glam_args)
                        __active_result_33738_alt_33741 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_nonfill_33737, 1), ))
                        (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_27732f5e90d943b1b185e4bc9e8718f6(_active_33733, _G_nonfill_33737, __active_33733_alt_33749, __active_33733_in_dense_33751, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_33738_alt_33741, finch_size(_active_33733, 0), finch_size(_G_nonfill_33737, 1))
                        __active_result_33738_stored_33747 = glam_dimension_size(__active_result_33738_alt_33741, 0)
                        __active_result_33738_use_dense_33744 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_use_dense_33744, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e1f565ca9de04cc994d381eacc82d582(__active_result_33738_stored_33747, __active_result_33738_alt_33741, __active_33733_alt_33749, __active_33733_in_dense_33751, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_33738_use_dense_33744)
                        __active_result_33738_stored_33747 = glam_release!(__active_result_33738_stored_33747, glam_args)
                        if __active_result_33738_use_dense_33744[]
                            _active_result_33738 = glam_release!(_active_result_33738, glam_args)
                            _active_result_33738 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_result_33738_alt_33741, 0), ))
                            (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_use_dense_33744, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_20398de47e1e49de8150ceab86db0732(__active_result_33738_alt_33741, __active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_use_dense_33744, _G_nonfill_33737, _active_33733, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_33738, finch_size(__active_result_33738_alt_33741, 0))
                        end
                    end
                else
                    __active_33733_use_dense_33752 = glam_release!(__active_33733_use_dense_33752, glam_args)
                    (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_46fcc011b3f644b096663e7f37c1703f(__active_33733_alt_33749, weight, _weight_prev_33732, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, G, degree, iter, max_iter, rank, teleport, tolerance, finch_size(__active_33733_alt_33749, 0))
                    if __active_result_33738_in_dense_33743[]
                        __active_result_33738_in_dense_33743 = glam_release!(__active_result_33738_in_dense_33743, glam_args)
                        _active_result_33738 = glam_release!(_active_result_33738, glam_args)
                        _active_result_33738 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_nonfill_33737, 1), ))
                        __active_result_33738_nnz_33746 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        __active_result_33738_use_dense_33744 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_result_33738_to_sparse_33745 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_to_sparse_33745, __active_result_33738_use_dense_33744, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_2365c3612d034f9796cfeca72db093a9(__active_33733_alt_33749, _G_nonfill_33737, __active_33733_in_dense_33751, __active_result_33738_alt_33741, _active_33733, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_33738, __active_result_33738_nnz_33746, __active_result_33738_use_dense_33744, __active_result_33738_to_sparse_33745, finch_size(__active_33733_alt_33749, 0), finch_size(_G_nonfill_33737, 1), finch_size(_active_result_33738, 0))
                        __active_result_33738_nnz_33746 = glam_release!(__active_result_33738_nnz_33746, glam_args)
                        if __active_result_33738_to_sparse_33745[]
                            __active_result_33738_to_sparse_33745 = glam_release!(__active_result_33738_to_sparse_33745, glam_args)
                            __active_result_33738_alt_33741 = glam_release!(__active_result_33738_alt_33741, glam_args)
                            __active_result_33738_alt_33741 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_result_33738, 0), ))
                            (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_use_dense_33744, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_dfaf1d15f2a949d6ae94eaaa8dc9a475(_active_result_33738, __active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_use_dense_33744, _G_nonfill_33737, _active_33733, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_33738_alt_33741, finch_size(_active_result_33738, 0))
                        else
                            __active_result_33738_to_sparse_33745 = glam_release!(__active_result_33738_to_sparse_33745, glam_args)
                        end
                    else
                        __active_result_33738_in_dense_33743 = glam_release!(__active_result_33738_in_dense_33743, glam_args)
                        __active_result_33738_alt_33741 = glam_release!(__active_result_33738_alt_33741, glam_args)
                        __active_result_33738_alt_33741 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_nonfill_33737, 1), ))
                        (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_c5ba843261424459ac27f5e8de5bcebf(__active_33733_alt_33749, _G_nonfill_33737, __active_33733_in_dense_33751, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_33738_alt_33741, finch_size(__active_33733_alt_33749, 0), finch_size(_G_nonfill_33737, 1))
                        __active_result_33738_stored_33747 = glam_dimension_size(__active_result_33738_alt_33741, 0)
                        __active_result_33738_use_dense_33744 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_use_dense_33744, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_e1f565ca9de04cc994d381eacc82d582(__active_result_33738_stored_33747, __active_result_33738_alt_33741, __active_33733_alt_33749, __active_33733_in_dense_33751, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_33738_use_dense_33744)
                        __active_result_33738_stored_33747 = glam_release!(__active_result_33738_stored_33747, glam_args)
                        if __active_result_33738_use_dense_33744[]
                            _active_result_33738 = glam_release!(_active_result_33738, glam_args)
                            _active_result_33738 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_result_33738_alt_33741, 0), ))
                            (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_use_dense_33744, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_20398de47e1e49de8150ceab86db0732(__active_result_33738_alt_33741, __active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_use_dense_33744, _G_nonfill_33737, _active_33733, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, _active_result_33738, finch_size(__active_result_33738_alt_33741, 0))
                        end
                    end
                end
                __active_result_33738_in_dense_33743 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, __active_result_33738_use_dense_33744, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, ) = kernel_dae96a7dfe48450fad87efe5f8ac6fad(__active_result_33738_use_dense_33744, __active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, weight, __active_result_33738_in_dense_33743)
                if __active_result_33738_use_dense_33744[]
                    __active_result_33738_use_dense_33744 = glam_release!(__active_result_33738_use_dense_33744, glam_args)
                    _new_rank_new_33735 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_33738, 0), ))
                    _new_rank_merged_33736 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_result_33738, 0), ))
                    (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_merged_33736, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_73d45d9522a8471fa471b0e27f552721(_active_result_33738, G, weight, _new_rank_last_33734, __active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _weight_prev_33732, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_33735, _new_rank_merged_33736, finch_size(_active_result_33738, 0), finch_size(G, 0))
                    _new_rank_last_33734 = glam_release!(_new_rank_last_33734, glam_args)
                    _new_rank_new_33735 = glam_release!(_new_rank_new_33735, glam_args)
                    weight = glam_release!(weight, glam_args)
                else
                    __active_result_33738_use_dense_33744 = glam_release!(__active_result_33738_use_dense_33744, glam_args)
                    _new_rank_new_33735 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_33738_alt_33741, 0), ))
                    _new_rank_merged_33736 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_result_33738_alt_33741, 0), ))
                    (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _new_rank_merged_33736, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_a1c50e22c67d415dae0114209dcab55b(__active_result_33738_alt_33741, G, weight, _new_rank_last_33734, __active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _weight_prev_33732, degree, iter, max_iter, rank, teleport, tolerance, _new_rank_new_33735, _new_rank_merged_33736, finch_size(__active_result_33738_alt_33741, 0), finch_size(G, 0))
                    _new_rank_last_33734 = glam_release!(_new_rank_last_33734, glam_args)
                    _new_rank_new_33735 = glam_release!(_new_rank_new_33735, glam_args)
                    weight = glam_release!(weight, glam_args)
                end
                _new_rank_last_33734 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_33736, 0), ))
                _new_rank_33723 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_new_rank_merged_33736, 0), ))
                rank_diff = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _condition_33731 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _condition_33731, _new_rank_33723, _new_rank_last_33734, _weight_prev_33732, G, degree, iter, max_iter, rank, teleport, tolerance, ) = kernel_a8e51af24da84a8dadde2fa901584efe(_new_rank_merged_33736, teleport, rank, iter, max_iter, tolerance, __active_33733_alt_33749, __active_33733_in_dense_33751, __active_result_33738_alt_33741, __active_result_33738_in_dense_33743, _G_nonfill_33737, _active_33733, _active_result_33738, _weight_prev_33732, G, degree, _new_rank_last_33734, _new_rank_33723, rank_diff, _condition_33731, finch_size(_new_rank_merged_33736, 0), finch_size(rank, 0), finch_size(_new_rank_33723, 0))
                _new_rank_merged_33736 = glam_release!(_new_rank_merged_33736, glam_args)
                rank_diff = glam_release!(rank_diff, glam_args)
            end
            _condition_33731 = glam_release!(_condition_33731, glam_args)
            break
        end
        _condition_33731 = glam_release!(_condition_33731, glam_args)
        __active_result_33738_in_alt_33748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_33733_in_dense_33751, __active_result_33738_in_alt_33748, rank, ) = kernel_445913f2e1a948a3b5c5baf87b643ace(__active_result_33738_in_dense_33743, __active_33733_in_dense_33751, rank, __active_result_33738_in_alt_33748)
        __active_33733_alt_33749 = glam_release!(__active_33733_alt_33749, glam_args)
        __active_result_33738_alt_33741 = glam_release!(__active_result_33738_alt_33741, glam_args)
        __active_result_33738_in_dense_33743 = glam_release!(__active_result_33738_in_dense_33743, glam_args)
        _G_nonfill_33737 = glam_release!(_G_nonfill_33737, glam_args)
        _active_33733 = glam_release!(_active_33733, glam_args)
        _active_result_33738 = glam_release!(_active_result_33738, glam_args)
        _degree_33721 = glam_release!(_degree_33721, glam_args)
        _new_rank_33723 = glam_release!(_new_rank_33723, glam_args)
        _new_rank_last_33734 = glam_release!(_new_rank_last_33734, glam_args)
        _weight_prev_33732 = glam_release!(_weight_prev_33732, glam_args)
        degree = glam_release!(degree, glam_args)
        iter = glam_release!(iter, glam_args)
        teleport = glam_release!(teleport, glam_args)
        if __active_result_33738_in_alt_33748[]
            __active_result_33738_in_alt_33748 = glam_release!(__active_result_33738_in_alt_33748, glam_args)
        else
            __active_result_33738_in_alt_33748 = glam_release!(__active_result_33738_in_alt_33748, glam_args)
        end
        __active_33733_in_alt_33756 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__active_33733_in_alt_33756, rank, ) = kernel_c98d54f1ed3948b3b3630a2f9c3e19de(__active_33733_in_dense_33751, rank, __active_33733_in_alt_33756)
        __active_33733_in_dense_33751 = glam_release!(__active_33733_in_dense_33751, glam_args)
        if __active_33733_in_alt_33756[]
            __active_33733_in_alt_33756 = glam_release!(__active_33733_in_alt_33756, glam_args)
        else
            __active_33733_in_alt_33756 = glam_release!(__active_33733_in_alt_33756, glam_args)
        end
        break
    end
    _condition_33731 = glam_release!(_condition_33731, glam_args)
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
